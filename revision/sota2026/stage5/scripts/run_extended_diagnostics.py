"""MoRO Stage 5: additive distribution, boundary, runtime and sensitivity.

Never edits or writes to historical experiment files. Each invocation gets a
new UUID-named output folder. All resampling strictly inside train folds.

Windows example:
  python scripts/run_extended_diagnostics.py --mode pilot --experiment diagnostics \
     --control "C:\\...\\sota5_no_resampling_control.csv"
  python scripts/run_extended_diagnostics.py --mode full --experiment diagnostics \
     --control "C:\\...\\sota5_no_resampling_control.csv" \
     --historical "C:\\...\\results_raw_folds.csv"
  python scripts/run_extended_diagnostics.py --mode full --experiment sensitivity \
     --control "C:\\...\\sota5_no_resampling_control.csv"

Explicit --skip-control-check is permitted only for engineering smoke tests;
results must not be published unless historical fold parity is confirmed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from diagnostic_metrics import distribution_snapshot, boundary_snapshot, verify_synthetic

SEED = 42
DATASETS = [
    ('banknote-authentication',1462),('diabetes',37),('ecoli',40671),
    ('glass',41),('heart-statlog',53),('page-blocks',30),
    ('parkinsons',1488),('vehicle',54),('vertebra-column',1524),('wdbc',1510)
]
METHODS = ('MoRO-G','MCSMOTE','VSSMOTE','GQEO','LEAO','UGO')
R_METHODS = ('MCSMOTE','VSSMOTE','GQEO','LEAO','UGO')

# Documented, pre-specified one-factor-at-a-time settings, not tuning.
#  VS-SMOTE k1=0,k2=k is ordinary SMOTE behavior according to its manual;
#  GQEO planarity switch is a targeted component comparison.
SWEEPS = {
    'MCSMOTE': [('thresh_0.05',{'thresh_qntl':0.05}),
                ('default',{}), ('thresh_0.20',{'thresh_qntl':0.20})],
    'VSSMOTE': [('k1_0_smote_like',{'k1':0}),
                ('default',{}),('k1_3',{'k1':3})],
    'GQEO': [('no_planarity',{'check_planarity':False}),
             ('default',{}),('k_7',{'k':7})],
    'LEAO': [('iters_25',{'iters':25}),('default',{}),
             ('iters_75',{'iters':75}),('prob_logistic',{'prob_type':'logistic'})],
    'UGO': [('generate_0.05',{'prop_generate':0.05}),
            ('default',{}),('generate_0.20',{'prop_generate':0.20}),
            ('sampling_0.30',{'prop_sampling':0.30}),
            ('sampling_0.70',{'prop_sampling':0.70})]
}

def resolve_rscript(cli):
    if cli:
        p=Path(cli)
        if not p.is_file(): raise FileNotFoundError(f'Rscript not found: {p}')
        return str(p)
    import shutil
    q=shutil.which('Rscript')
    if q: return q
    import glob
    found=[]
    for env in ('ProgramFiles','ProgramW6432'):
        root=os.environ.get(env)
        if root: found.extend(glob.glob(str(Path(root)/'R'/'R-*'/'bin'/'Rscript.exe')))
    if found: return sorted(found)[-1]
    raise RuntimeError('Cannot find Rscript. Supply --rscript C:\\Program Files\\R\\R-4.6.2\\bin\\Rscript.exe')


def models():
    return {
        'LR':LogisticRegression(max_iter=2000,solver='lbfgs'),
        'LinearSVC':LinearSVC(),
        'RF':RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=1),
    }


def ap_metric(model,xte,yte):
    classes = np.unique(yte)
    if hasattr(model, 'predict_proba'):
        sc=model.predict_proba(xte)
        sc=sc[:,1] if sc.shape[1]==2 else sc
    else:
        sc=model.decision_function(xte)
    if len(classes)==2:
        return float(average_precision_score(yte,sc))
    if np.ndim(sc)!=2 or np.shape(sc)[1]!=len(classes):
        return float('nan')
    return float(average_precision_score(np.eye(len(classes))[yte],sc,average='macro'))


def fit_evaluate(xtrain,ytrain,xtest,ytest,model_names):
    rows=[]
    for name in model_names:
        model=models()[name]
        model.fit(xtrain,ytrain)
        pred=model.predict(xtest)
        rows.append({'classifier':name,
                     'f1_macro':float(f1_score(ytest,pred,average='macro',zero_division=0)),
                     'accuracy':float(accuracy_score(ytest,pred)),
                     'avg_precision':ap_metric(model,xtest,ytest)})
    return rows


def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def load_dataset(name,did,data_dir,target_column):
    if data_dir:
        npz = Path(data_dir)/f'{name}.npz'
        csvpath = Path(data_dir)/f'{name}.csv'
        if npz.exists():
            with np.load(npz,allow_pickle=False) as data:
                x=data['X']; y=data['y']
            return pd.DataFrame(x),np.asarray(y)
        if csvpath.exists():
            df=pd.read_csv(csvpath)
            if target_column not in df:
                raise ValueError(f'{csvpath}: target column {target_column!r} not found')
            y=df.pop(target_column).to_numpy()
            return df,y
        raise FileNotFoundError(f'Missing local dataset {npz} or {csvpath}')
    try:
        import openml
    except ImportError as exc:
        raise ImportError('Install openml offline, or provide --data-dir with named npz/csv files') from exc
    ds = openml.datasets.get_dataset(did)
    frame, target, _, _ = ds.get_data(dataset_format='dataframe',target=ds.default_target_attribute)
    nonnum=[c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
    if nonnum:
        raise ValueError(f'{name}: unexpected nonnumeric features {nonnum}')
    return frame,np.asarray(target)


def read_reference(csv_path, key_cols):
    if not csv_path:return {}
    df=pd.read_csv(csv_path)
    if 'dataset' not in df:raise ValueError(f'{csv_path}: dataset column missing')
    # Normalize None label only for reference indexing, no historical mutation.
    if 'sampler' in df:df['sampler']=df.sampler.fillna('None')
    ref={}
    for _,row in df.iterrows():
        key=tuple(str(row[c]) for c in key_cols)
        if key in ref:raise ValueError(f'Duplicate reference key {key}')
        ref[key]=row
    return ref


def check_control(data_name,fold,xtr,ytr,xte,yte,reference,required):
    scores=fit_evaluate(xtr,ytr,xte,yte,('LR','LinearSVC','RF'))
    audit=[]
    for sc in scores:
        key=(data_name,str(fold),sc['classifier'])
        if reference:
            if key not in reference:raise ValueError(f'Missing control reference: {key}')
            expected=reference[key]
            for metric in ('f1_macro','accuracy'):
                if not np.isclose(sc[metric],float(expected[metric]),rtol=0,atol=1e-11):
                    raise ValueError(f'CONTROL PARITY FAILURE {key} {metric}: '
                                     f'new={sc[metric]} historical={expected[metric]}')
        elif required:
            raise ValueError('Publication run requires control CSV, unless --skip-control-check')
        audit.append(dict(dataset=data_name,fold=fold,**sc,
                          control_match=bool(reference)))
    return audit


def load_moro_class(path):
    p=Path(path)
    if not p.is_file():raise FileNotFoundError(f'Historical MoRO implementation not found: {p}')
    spec=importlib.util.spec_from_file_location('moro_historical_code_readonly',str(p))
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec.loader.exec_module(m)
    if not hasattr(m,'MoROGSamplerV3'):
        raise AttributeError('Expected historical class MoROGSamplerV3; wrong code version')
    return m.MoROGSamplerV3


def run_moro(cls,xtr,ytr,repeats,warmup):
    times=[]; xr=yr=None
    for i in range(warmup+repeats):
        sampler=cls(k_neighbors=5,k_borderline=15,maj_ratio_thr=.30,alpha=6.,
                    max_majority_for_gate=2000,random_state=SEED,use_gate=True,
                    max_attempts_per_sample=12,p_floor=.15,p_ceil=.98,
                    fallback_accept=True)
        t0=time.perf_counter()
        x_new,y_new=sampler.fit_resample(xtr,ytr)
        elapsed=time.perf_counter()-t0
        if i>=warmup:
            times.append(elapsed)
            if xr is None:xr,yr=x_new,y_new
    # Historical sampler explicitly appends original data, then synthetic rows.
    # Verify this before using positional extraction.
    n=len(ytr)
    if not (np.array_equal(yr[:n],ytr) and np.allclose(xr[:n],xtr,rtol=0,atol=1e-12)):
        raise ValueError('Historical MoROGSamplerV3 did not preserve original prefix')
    return xr,yr,np.asarray(xr[n:]),np.asarray(yr[n:]),times,{'RVersion':'Python-historical'}


def r_bridge(rscript,bridge,xtr,ytr,method,ugo_clf,seed,repeats,warmup,overrides,label,timeout):
    with tempfile.TemporaryDirectory(prefix='moro_stage5_') as temp:
        p=Path(temp)
        cols=[f'feature_{i}' for i in range(xtr.shape[1])]
        pd.DataFrame(xtr,columns=cols).to_csv(p/'x_in.csv',index=False,float_format='%.17g')
        pd.DataFrame({'label':ytr.astype(str)}).to_csv(p/'y_in.csv',index=False)
        params='-' if not overrides else ';'.join(f'{k}={str(v).upper() if isinstance(v,bool) else v}' for k,v in overrides.items())
        cmd=[rscript,'--vanilla',str(bridge),method,ugo_clf,
             str(p/'x_in.csv'),str(p/'y_in.csv'),str(p/'x_out.csv'),str(p/'y_out.csv'),
             str(p/'xsyn.csv'),str(p/'ysyn.csv'),str(seed),str(repeats),str(warmup),params,label]
        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,check=False)
        if proc.returncode:
            raise RuntimeError(f'R bridge failed ({proc.returncode}): {proc.stderr[-2300:]}')
        log={}
        for line in proc.stdout.splitlines():
            if '=' in line:
                key,value=line.split('=',1)
                log[key]=value
        if 'SAMPLER_ELAPSED_S' not in log:
            raise RuntimeError('R bridge returned no sampler-only times')
        times=[float(v) for v in log['SAMPLER_ELAPSED_S'].split(',')]
        if len(times)!=repeats or any(not np.isfinite(x) or x<0 for x in times):
            raise RuntimeError('R returned invalid times')
        xr=pd.read_csv(p/'x_out.csv').to_numpy(dtype=float)
        yr=pd.read_csv(p/'y_out.csv',dtype={'label':'str'})['label'].astype(int).to_numpy()
        syn_df=pd.read_csv(p/'xsyn.csv')
        xsyn=syn_df.to_numpy(dtype=float)
        ysyn=pd.read_csv(p/'ysyn.csv',dtype={'label':'str'})['label'].astype(int).to_numpy()
        return xr,yr,xsyn,ysyn,times,log


def fail_or_continue(exc,rec,strict):
    rec['status']='FAILED';rec['error']=repr(exc)
    if strict:raise exc


def csv_append(path,rows):
    if not rows:return
    path=Path(path)
    with open(path,'a',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]),extrasaction='ignore')
        if fh.tell()==0:writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',choices=('pilot','full'),default='pilot')
    parser.add_argument('--experiment',choices=('diagnostics','sensitivity','all'),default='diagnostics')
    parser.add_argument('--rscript',default=None)
    parser.add_argument('--moro-source',default=None,help='Unmodified new_pipeline.py from historical run')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--data-dir',default=None,help='Offline datasets: <dataset>.npz (X,y) or .csv (target)')
    parser.add_argument('--target-column',default='target')
    parser.add_argument('--control',default=None,help='sota5_no_resampling_control.csv; parity checked')
    parser.add_argument('--historical',default=None,help='Original results_raw_folds CSV; MoRO-G parity checked')
    parser.add_argument('--skip-control-check',action='store_true',help='Smoke tests ONLY; not for publication')
    parser.add_argument('--runtime-repeats',type=int,default=3)
    parser.add_argument('--runtime-warmup',type=int,default=1)
    parser.add_argument('--timeout',type=int,default=1800)
    parser.add_argument('--output-root',default=None)
    args=parser.parse_args()
    if args.runtime_repeats<1 or args.runtime_warmup<0:parser.error('invalid repetitions')
    if not args.skip_control_check and not args.control:
        parser.error('Provide --control for valid research run or --skip-control-check for smoke test')
    if args.experiment!='diagnostics' and 'MoRO-G' in args.methods:
        print('NOTE: MoRO-G sensitivity was already evaluated historically; only its baseline diagnostic is repeated.')
    script_dir=Path(__file__).resolve().parent
    bridge=script_dir/'imbalancekit_diagnostics_bridge.R'
    if not bridge.is_file():raise FileNotFoundError(bridge)
    rscript=resolve_rscript(args.rscript) if any(m in R_METHODS for m in args.methods) else None
    original=args.moro_source or str(script_dir.parent/'historical_reference'/'new_pipeline.py')
    moro_cls=load_moro_class(original) if 'MoRO-G' in args.methods else None
    control_ref=read_reference(args.control,('dataset','fold','classifier'))
    hist_ref=read_reference(args.historical,('dataset','fold','classifier','sampler'))
    if args.mode=='full' and 'MoRO-G' in args.methods and not args.historical:
        print('WARNING: historical MoRO-G parity cannot be checked without --historical CSV')
    root=Path(args.output_root or script_dir.parent/'results')
    root.mkdir(parents=True,exist_ok=True)
    run=root/f'stage5_{args.mode}_{args.experiment}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
    run.mkdir(parents=False,exist_ok=False)
    metadata=dict(mode=args.mode,experiment=args.experiment,methods=args.methods,
                  seed=SEED,description='New diagnostics only; no old outputs changed',
                  runtime_repeats=args.runtime_repeats,runtime_warmup=args.runtime_warmup,
                  runtime_scope='MoRO Python sampler-only perf_counter; R in-process proc.time elapsed',
                  rscript=rscript, historical_moro_source=original if moro_cls else None,
                  historical_moro_sha256=hash_file(original) if moro_cls else None,
                  bridge_sha256=hash_file(bridge), control_reference=args.control,
                  historical_result_reference=args.historical,
                  parity_required=not args.skip_control_check,
                  caveats=['No mixed-feature SOTA extrapolation',
                           'UGO binary LR/RF only, internal classifier may differ from sklearn',
                           'No gate ablation for non-gated algorithms',
                           'Diagnostics on original train folds, no test-fold inspection'],
                  sensitivity_grid=SWEEPS)
    (run/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Output:',run,flush=True)
    failed=[]; succeeded=0
    for name,did in DATASETS[:1] if args.mode=='pilot' else DATASETS:
        xdf,yraw=load_dataset(name,did,args.data_dir,args.target_column)
        y=LabelEncoder().fit_transform(yraw)
        n_classes=len(np.unique(y))
        folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(xdf,y)
        for fold,(train_idx,test_idx) in enumerate(folds,start=1):
            if args.mode=='pilot' and fold>1:break
            pre=Pipeline([('imputer',SimpleImputer(strategy='median')),
                          ('scaler',StandardScaler())])
            xtr=np.asarray(pre.fit_transform(xdf.iloc[train_idx]),dtype=float)
            xte=np.asarray(pre.transform(xdf.iloc[test_idx]),dtype=float)
            ytr,yte=y[train_idx],y[test_idx]
            audit=check_control(name,fold,xtr,ytr,xte,yte,control_ref,not args.skip_control_check)
            csv_append(run/'control_audit.csv',audit)
            print(f'{name} fold {fold}: control checked',flush=True)
            for method in args.methods:
                model_names=['LR','RF'] if method=='UGO' else ['LR','LinearSVC','RF']
                if method=='UGO' and n_classes!=2:
                    csv_append(run/'run_status.csv',[dict(dataset=name,openml_id=did,fold=fold,method=method,
                             setting='default',status='SKIPPED',reason='UGO multiclass excluded in Stage3 protocol')])
                    continue
                if method=='MoRO-G':
                    settings=[('default',{})] if args.experiment in ('diagnostics','all') else []
                elif args.experiment=='diagnostics':
                    settings=[('default',{})]
                else:
                    settings=SWEEPS[method]
                for setting,overrides in settings:
                    status=dict(dataset=name,openml_id=did,fold=fold,method=method,
                                setting=setting,status='OK',reason='')
                    try:
                        is_base=(setting=='default')
                        # Sample-only execution, repeated inside R for package methods.
                        for ugo_clf,selected_models in ([('LogReg',['LR']),('RF',['RF'])]
                                                       if method=='UGO' else [('NA',model_names)]):
                            row=dict(status,ugo_internal_classifier=ugo_clf if method=='UGO' else '',
                                     n_classes=n_classes)
                            if method=='MoRO-G':
                                xr,yr,xsyn,ysyn,times,log=run_moro(moro_cls,xtr,ytr,
                                    args.runtime_repeats,args.runtime_warmup)
                            else:
                                xr,yr,xsyn,ysyn,times,log=r_bridge(
                                    rscript,bridge,xtr,ytr,method,ugo_clf,SEED+fold,
                                    args.runtime_repeats,args.runtime_warmup,
                                    overrides,f'{name}_fold{fold}_{setting}',args.timeout)
                            verify_synthetic(xtr,ytr,xr,yr,xsyn,ysyn)
                            row.update(before_n=len(ytr),after_n=len(yr),synthetic_n=len(ysyn),
                                       runtime_median_s=float(np.median(times)),
                                       runtime_mean_s=float(np.mean(times)),
                                       package_version=log.get('PACKAGE_VERSION','historical_Python'),
                                       ugo_stop_reason=log.get('UGO_STOP_REASON',''),
                                       ugo_n_iter=log.get('UGO_N_ITER',''))
                            # Times table is generated even for sensitivity; comparisons
                            # should use setting==default and matching model scope.
                            csv_append(run/'runtime_repetitions.csv',[
                                dict(dataset=name,fold=fold,method=method,setting=setting,
                                     classifier_scope=ugo_clf if method=='UGO' else 'model_agnostic',
                                     repetition=i+1,seconds=v,measurement='sampler-only')
                                for i,v in enumerate(times)])
                            if args.experiment in ('diagnostics','all') and is_base:
                                distribution=distribution_snapshot(xtr,ytr,xr,yr)
                                boundary=boundary_snapshot(xtr,ytr,xsyn,ysyn,
                                                  k=5,max_ref=2000,seed=SEED+fold)
                                csv_append(run/'distribution_boundary_folds.csv',[
                                    dict(row,**distribution,**boundary)])
                            # Sensitivity runs always score; main diagnostics score
                            # MoRO-G to audit historical re-production.
                            if args.experiment in ('sensitivity','all') or method=='MoRO-G':
                                scores=fit_evaluate(xr,yr,xte,yte,selected_models)
                                for sc in scores:
                                    csv_append(run/'sensitivity_scores.csv',[dict(row,**sc)])
                                    if method=='MoRO-G' and is_base and hist_ref:
                                        key=(name,str(fold),sc['classifier'],'MoRO-G(v2)')
                                        if key not in hist_ref:raise ValueError(f'Historical MoRO-G key missing {key}')
                                        old=hist_ref[key]
                                        for met in ('f1_macro','accuracy'):
                                            if not np.isclose(sc[met],float(old[met]),rtol=0,atol=1e-11):
                                                raise ValueError(f'MoRO-G parity failure: {key} {met}: '
                                                                 f'{sc[met]} versus {old[met]}')
                            csv_append(run/'completed_configs.csv',[row])
                        csv_append(run/'run_status.csv',[status])
                        succeeded+=1
                        print(f' {method:9s} {setting:16s} OK',flush=True)
                    except Exception as exc:
                        status.update(status='FAILED',reason=str(exc)[:2000])
                        csv_append(run/'run_status.csv',[status]);failed.append(status)
                        print(f' {method:9s} {setting:16s} FAILED: {exc}',flush=True)
                        # Never silently present partial runs as complete publication evidence.
    metadata['finished']=True
    metadata['success_configs']=succeeded
    metadata['failure_configs']=len(failed)
    metadata['publication_ready']=bool(
        not failed and not args.skip_control_check and args.mode=='full'
        and (set(args.methods) == set(METHODS) if args.experiment in ('diagnostics','all')
             else set(args.methods)==set(R_METHODS))
        and (args.experiment=='sensitivity' or bool(hist_ref)))
    metadata['protocol_checks_passed']=bool(not failed and not args.skip_control_check and args.mode=='full')
    (run/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    if failed:
        (run/'failures.json').write_text(json.dumps(failed,indent=2),encoding='utf-8')
    print('Completed',succeeded,'configs;',len(failed),'failures. Output:',run)
    if args.mode=='pilot':print('PILOT ONLY: never use pilot values in manuscript.')
    if failed:sys.exit(2)

if __name__=='__main__':
    main()
