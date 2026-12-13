"""Read Stage5 completed run and create auditable diagnostic summaries.

Only read new Stage5 run CSVs, write named NEW files into a separate output
subdirectory. No original input file is ever modified or overwritten.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd


def safe_csv(path):
    p=Path(path)
    return pd.read_csv(p) if p.exists() else None


def read_and_summarize(run):
    run=Path(run)
    md=json.loads((run/'metadata.json').read_text(encoding='utf-8'))
    out=run/'summary_stage5'
    out.mkdir(exist_ok=False)
    status=safe_csv(run/'run_status.csv')
    if status is None:raise ValueError('No run_status.csv; did the experiment run?')
    failures=status[status.status=='FAILED']
    if len(failures):
        print(f'WARNING: {len(failures)} failed configurations; results incomplete.')
    report={
        'mode':md.get('mode'), 'experiment':md.get('experiment'),
        'methods':md.get('methods'),
        'complete': len(failures)==0 and md.get('mode')=='full',
        'publication_ready':md.get('publication_ready',False),
        'configs_ok':int((status.status=='OK').sum()),
        'configs_failed':int((status.status=='FAILED').sum()),
        'configs_skipped':int((status.status=='SKIPPED').sum()),
        'comparison_warning':'Do not merge different coverage; R vs Python runtime includes language/library implementation differences',
    }
    d=safe_csv(run/'distribution_boundary_folds.csv')
    if d is not None:
        numerical=[c for c in ['BeforeMean','AfterMean','BeforeStd','AfterStd',
                     'MeanShiftAbs','StdShiftAbs','GeneratedCount','SynDm',
                     'SynDo','SynSeparation','SynRiskFraction','SynNearestWrongFraction',
                     'SynN','runtime_median_s'] if c in d]
        result=d.groupby(['method','ugo_internal_classifier'],dropna=False)[numerical].mean().reset_index()
        result.to_csv(out/'distribution_boundary_summary.csv',index=False)
        # For model-agnostic four methods, each dataset-fold is one sampler
        # output and should NEVER be counted three times because 3 classifiers ran.
        report['diagnostic_rows']=len(d)
    tim=safe_csv(run/'runtime_repetitions.csv')
    if tim is not None:
        base=tim[tim.setting=='default']
        tm=base.groupby(['method','classifier_scope'],dropna=False)['seconds'].agg(
                 mean='mean',median='median',std='std',n='count').reset_index()
        tm.to_csv(out/'runtime_summary.csv',index=False)
        report['runtime_repetitions']=len(tim)
    sen=safe_csv(run/'sensitivity_scores.csv')
    if sen is not None:
        detail=sen.groupby(['method','setting','classifier'],dropna=False).agg(
            mean_f1=('f1_macro','mean'),mean_accuracy=('accuracy','mean'),
            mean_ap=('avg_precision','mean'),n_folds=('f1_macro','size')).reset_index()
        detail.to_csv(out/'sensitivity_mean_scores.csv',index=False)
        defaults=sen[sen.setting=='default'][['dataset','fold','method','classifier','f1_macro']].rename(
                 columns={'f1_macro':'f1_default'})
        alt=sen.merge(defaults,on=['dataset','fold','method','classifier'],how='left',validate='many_to_one')
        alt['delta_f1']=alt.f1_macro-alt.f1_default
        alt_summary=alt.groupby(['method','setting','classifier'],dropna=False).agg(
            delta_mean=('delta_f1','mean'),delta_std=('delta_f1','std'),
            n=('delta_f1','size'),missing_default=('f1_default',lambda s:int(s.isna().sum()))).reset_index()
        alt_summary.to_csv(out/'sensitivity_delta_to_default.csv',index=False)
        report['sensitivity_score_rows']=len(sen)
        report['parity_note']='No claimed parity to historical F1 unless --historical and --control verified.'
    (out/'SUMMARY_METADATA.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Summaries saved to:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True,help='Stage5 output folder containing metadata.json')
    args=p.parse_args()
    read_and_summarize(args.run)
