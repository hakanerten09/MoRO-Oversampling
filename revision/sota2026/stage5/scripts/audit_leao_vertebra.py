#!/usr/bin/env python3
"""Targeted, reproducible audit of LEAO synthetic samples for Vertebra Column.

Place this file alongside Stage5's run_extended_diagnostics.py and
imbalancekit_diagnostics_bridge.R. Requires the *existing* Stage5 environment.
Does not update prior results. Uses original training folds only for diagnostics.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import time
import uuid
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from run_extended_diagnostics import (
    SEED, check_control, load_dataset, r_bridge, resolve_rscript,
    read_reference, hash_file
)
from diagnostic_metrics import distribution_snapshot, verify_synthetic

NAME = 'vertebra-column'
OPENML_ID = 1524


def col_metrics(train, syn, labels):
    """Independent per-column audit for synthetic records only."""
    nfeatures=train.shape[1]
    stats=[]
    for col in range(nfeatures):
        original=train[:,col]
        generated=syn[:,col]
        omin,omax=map(float,(original.min(), original.max()))
        avg,sd=float(original.mean()),float(original.std(ddof=0))
        sd_safe=max(sd,1e-12)
        abs_z=np.abs((generated-avg)/sd_safe)
        outside=(generated < omin-1e-10) | (generated > omax+1e-10)
        stats.append({
            'feature_index_0_based':col,
            'feature_name':str(labels[col]),
            'train_mean':avg,'train_sd':sd,
            'train_min':omin,'train_max':omax,
            'synthetic_min':float(generated.min()),
            'synthetic_max':float(generated.max()),
            'synthetic_p01':float(np.quantile(generated,0.01)),
            'synthetic_p99':float(np.quantile(generated,0.99)),
            'synthetic_outside_train_range_n':int(outside.sum()),
            'synthetic_outside_train_range_fraction':float(outside.mean()),
            'synthetic_abs_z_max':float(abs_z.max()),
            'synthetic_abs_z_gt5_n':int((abs_z>5).sum()),
            'synthetic_abs_z_gt10_n':int((abs_z>10).sum()),
        })
    return stats


def audit(args):
    script_dir=Path(__file__).resolve().parent
    bridge=script_dir/'imbalancekit_diagnostics_bridge.R'
    if not bridge.is_file():
        raise FileNotFoundError('Copy this script into the Stage5 scripts directory; R bridge not found')
    if not args.control:
        raise ValueError('Historical --control reference required for a valid fold-matched audit')
    control=read_reference(args.control,('dataset','fold','classifier'))
    recorded=pd.read_csv(args.reference) if args.reference else None
    if recorded is not None:
        needed=recorded.loc[(recorded['dataset']==NAME)&(recorded['method']=='LEAO') &
                           (recorded['setting']=='default')]
        if len(needed)!=5:
            raise ValueError(f'Expected exactly five reference LEAO Vertebra rows, saw {len(needed)}')
        reference=needed.set_index('fold')
    else:
        reference=None
    rscript=resolve_rscript(args.rscript)
    data,labels_raw=load_dataset(NAME,OPENML_ID,args.data_dir,args.target_column)
    y=LabelEncoder().fit_transform(labels_raw)
    if len(data)!=310 or len(np.unique(y))!=2:
        raise ValueError('Wrong OpenML target version: expected 310 examples, 2 classes')
    output_root=Path(args.output_root or script_dir.parent/'results')
    output=output_root/f'leao_vertebra_audit_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
    output.mkdir(parents=True,exist_ok=False)
    meta={'dataset':NAME,'openml_id':OPENML_ID,'seed':SEED,
          'reference':args.reference,'control':args.control,
          'Rscript':rscript,'r_bridge_sha256':hash_file(bridge),
          'status':'RUNNING'}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    folds=[];features=[];outliers=[];synthetics=[]
    ref_mismatch=[]
    split=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(data,y)
    for fold,(tr_idx,te_idx) in enumerate(split,start=1):
        pre=Pipeline([('imputer',SimpleImputer(strategy='median')),
                      ('scaler',StandardScaler())])
        xtr=np.asarray(pre.fit_transform(data.iloc[tr_idx]),dtype=float)
        xte=np.asarray(pre.transform(data.iloc[te_idx]),dtype=float)
        ytr,yte=y[tr_idx],y[te_idx]
        check_control(NAME,fold,xtr,ytr,xte,yte,control,required=True)
        xr,yr,xsyn,ysyn,times,log=r_bridge(
            rscript,bridge,xtr,ytr,'LEAO','NA',SEED+fold,
            1,0,{},f'{NAME}_fold{fold}_audit',args.timeout)
        verify_synthetic(xtr,ytr,xr,yr,xsyn,ysyn)
        dist=distribution_snapshot(xtr,ytr,xr,yr)
        ref_std=None;ref_syn=None
        if reference is not None:
            ref_std=float(reference.loc[fold,'StdShiftAbs'])
            ref_syn=int(reference.loc[fold,'synthetic_n'])
            if len(xsyn)!=ref_syn or abs(dist['StdShiftAbs']-ref_std)>1e-7:
                ref_mismatch.append(f'Fold {fold}: new std shift {dist["StdShiftAbs"]} versus {ref_std}; synthetic {len(xsyn)} versus {ref_syn}')
        labels=list(data.columns)
        feature_rows=col_metrics(xtr,xsyn,labels)
        for row in feature_rows:row['fold']=fold
        features.extend(feature_rows)
        train_mean=xtr.mean(axis=0)
        train_sd=np.maximum(xtr.std(axis=0,ddof=0),1e-12)
        z=np.abs((xsyn-train_mean)/train_sd)
        for i in range(len(xsyn)):
            arg=int(np.argmax(z[i]))
            outliers.append({'fold':fold,'synthetic_index':i,
                             'class_label':int(ysyn[i]),
                             'max_abs_z':float(z[i,arg]),
                             'most_extreme_feature_index':arg,
                             'most_extreme_feature':str(labels[arg]),
                             'count_abs_z_gt5':int((z[i]>5).sum())})
            if args.save_synthetic:
                synthetics.append(dict(fold=fold,synthetic_index=i,
                                       class_label=int(ysyn[i]),
                                       **{f'feature_{j}':float(v) for j,v in enumerate(xsyn[i])}))
        folds.append({'dataset':NAME,'fold':fold,'before_n':len(xtr),
                      'after_n':len(xr),'synthetic_n':len(xsyn),
                      'StdShiftAbs':dist['StdShiftAbs'],
                      'MeanShiftAbs':dist['MeanShiftAbs'],
                      'reference_StdShiftAbs':ref_std,
                      'max_abs_z':float(np.max(z)),
                      'synthetic_rows_with_any_z_gt5':int(np.any(z>5,axis=1).sum()),
                      'out_of_range_synthetic_rows':int(
                          np.any((xsyn<xtr.min(axis=0)-1e-10)|
                                 (xsyn>xtr.max(axis=0)+1e-10),axis=1).sum()),
                      'sampler_seconds':times[0]})
        print(f'fold {fold}: reproduced StdShiftAbs={dist["StdShiftAbs"]:.6f}; '
              f'max |z|={np.max(z):.2f}; out-of-range synthetic rows '
              f'{folds[-1]["out_of_range_synthetic_rows"]}/{len(xsyn)}',flush=True)
    def save(name,rows):
        pd.DataFrame(rows).to_csv(output/name,index=False,float_format='%.17g')
    save('fold_summary.csv',folds)
    save('feature_outlier_audit.csv',features)
    save('synthetic_outlier_ranking.csv',sorted(outliers,key=lambda x:-x['max_abs_z']))
    if args.save_synthetic:
        save('synthetic_samples.csv',synthetics)
    meta.update(status='OK' if not ref_mismatch else 'REFERENCE_MISMATCH',
                reference_mismatch=ref_mismatch,n_folds=len(folds),
                n_synthetic=len(outliers),reference_verified=reference is not None and not ref_mismatch)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    if ref_mismatch:
        print('WARNING: LEAO results differ from the original Stage5 run:',*ref_mismatch,sep='\n')
        print('Audit outputs saved under:',output)
        raise SystemExit(2)
    print('VERIFIED targeted audit; output:',output)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--control',required=True,help='Stage3 sota5_no_resampling_control.csv')
    ap.add_argument('--reference',required=True,help='Stage5 diagnostics distribution_boundary_folds.csv')
    ap.add_argument('--rscript',default=None)
    ap.add_argument('--data-dir',default=None)
    ap.add_argument('--target-column',default='target')
    ap.add_argument('--output-root',default=None)
    ap.add_argument('--timeout',type=int,default=1800)
    ap.add_argument('--save-synthetic',action='store_true',help='Include synthetic vectors for a feature-level diagnosis')
    audit(ap.parse_args())

if __name__=='__main__':
    main()
