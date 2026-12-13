#!/usr/bin/env python3
"""Reproducible, additive unified analysis of historical MoRO + recent journal oversamplers.

Requires Python >=3.9 and scipy. Reads CSV inputs; creates no new training samples.
Never alters original data. Scopes are intentionally non-overlapping statistical families.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict, Counter
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

F4 = ('MCSMOTE','VSSMOTE','GQEO','LEAO')
M0 = ('None','SMOTE','ADASYN','BorderlineSMOTE','SVMSMOTE','KMeansSMOTE',
      'SMOTE+Tomek','SMOTE+ENN','MoRO-G','MoRO-G(no_gate)')
M3 = ('SMOTE-IPF','KWSMOTE-2025','RE-SMOTE-2024')
OLD_NAMES={'MoRO-G(v2)':'MoRO-G','MoRO-G(v2,no_gate)':'MoRO-G(no_gate)',
           'MoRO-Mix(full,v2)':'MoRO-Mix','MoRO-Mix(full,v2,no_gate)':'MoRO-Mix(no_gate)'}
SOTA_IDS={'1462','37','40671','41','53','30','1488','54','1524','1510'}
BIN_IDS={'1462','37','53','1488','1524','1510'}
METRICS=('f1_macro','accuracy','avg_precision')


def csvrows(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open('r',encoding='utf-8-sig',newline='') as fh:
        return list(csv.DictReader(fh))

def csvwrite(path, rows, cols):
    with path.open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=cols,extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

def numeric(x):
    try: return float(x)
    except (TypeError,ValueError): return float('nan')

def load_data(root):
    data={}; sources=Counter(); ignored=Counter()
    files=[('historical','results_raw_folds(20260903-202647).csv'),
           ('recent3','recent3_resmote_raw_folds.csv'),
           ('sota5','sota5_raw_folds(3).csv')]
    for source,fname in files:
        for r in csvrows(root/fname):
            if source=='historical': valid=r['OK']=='1' and r['detected_type']=='numeric'
            elif source=='recent3': valid=r['SamplingOK']=='1' and r['ModelOK']=='1'
            else: valid=r['status']=='OK' and r['SamplingOK']=='1' and r['ModelOK']=='1'
            if not valid:
                ignored[(source,r.get('status') or 'not-success')]+=1
                continue
            m=OLD_NAMES.get(r['sampler'],r['sampler'])
            if r['openml_id'] not in SOTA_IDS:
                ignored[(source,'out-of-numeric-scope')]+=1
                continue
            k=(r['openml_id'],r['classifier'],int(r['fold']),m)
            assert k not in data, f'duplicate method/fold {k}'
            vals={x:numeric(r.get(x)) for x in METRICS}
            assert all(math.isfinite(z) for z in vals.values()),(source,k,vals)
            data[k]={'dataset':r['dataset'],'method':m,'source':source,**vals}
            sources[source]+=1
    return data,sources,ignored

def keys_for_scope(data, ids, classifiers):
    return sorted(set((id,cl) for id,cl,fold,m in data if id in ids and cl in classifiers))

def summarize_scope(data, scope, ids, classifiers, methods):
    keys=keys_for_scope(data,ids,classifiers)
    exp=len(ids)*len(classifiers)
    assert len(keys)==exp,(scope,'expected',exp,'actual',len(keys))
    block=[]
    for id,cl in keys:
        d=next(data[(id,cl,1,m)]['dataset'] for m in methods if (id,cl,1,m) in data)
        for m in methods:
            records=[data.get((id,cl,i,m)) for i in range(1,6)]
            assert all(records),(scope,id,cl,m,'missing fold', [i for i,x in enumerate(records,1) if x is None])
            row={'scope':scope,'openml_id':id,'dataset':d,'classifier':cl,'method':m,
                 'mean_f1':mean(z['f1_macro'] for z in records),
                 'mean_accuracy':mean(z['accuracy'] for z in records),
                 'mean_ap':mean(z['avg_precision'] for z in records),
                 'fold_std_f1':stdev(z['f1_macro'] for z in records),
                 'min_fold_f1':min(z['f1_macro'] for z in records),
                 'n_folds':5,'source':records[0]['source']}
            block.append(row)
    look={(r['openml_id'],r['classifier'],r['method']):r for r in block}
    # Ranks are calculated separately within each valid matched analysis scope.
    for id,cl in keys:
        vals=[look[(id,cl,m)]['mean_f1'] for m in methods]
        ranks=rankdata([-v for v in vals],method='average')
        for m,rank in zip(methods,ranks):look[(id,cl,m)]['rank']=rank
    summary=[]
    for m in methods:
        rr=[r for r in block if r['method']==m]
        summary.append({'scope':scope,'method':m,'blocks':len(rr),'folds':len(rr)*5,
              'mean_f1':mean(r['mean_f1'] for r in rr),
              'mean_accuracy':mean(r['mean_accuracy'] for r in rr),
              'mean_ap':mean(r['mean_ap'] for r in rr),
              'mean_rank':mean(r['rank'] for r in rr),
              'mean_fold_std_f1':mean(r['fold_std_f1'] for r in rr),
              'mean_min_fold_f1':mean(r['min_fold_f1'] for r in rr)})
    summary.sort(key=lambda x:-x['mean_f1'])
    top2=[]
    for id,cl in keys:
        rr=sorted((look[(id,cl,m)] for m in methods),key=lambda x:(-x['mean_f1'],-x['mean_accuracy'],x['method']))
        for i,r in enumerate(rr[:2],1):
            top2.append({'scope':scope,'dataset':r['dataset'],'openml_id':id,
                         'classifier':cl,'position':i,'method':r['method'],
                         'mean_f1':r['mean_f1'],'mean_accuracy':r['mean_accuracy'],
                         'mean_ap':r['mean_ap']})
    return keys,block,summary,top2,look

def holm_adjust(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]); adj=[None]*len(ps); seen=0
    for rank,i in enumerate(order):
        seen=max(seen, (len(ps)-rank)*ps[i]);adj[i]=min(1.,seen)
    return adj

def inferential(keys,look,methods,unit='dataset_classifier'):
    # Dataset aggregation reduces pseudoreplication from multiple classifiers.
    if unit=='dataset':
        grouped=defaultdict(list)
        for id,cl in keys: grouped[id].append(cl)
        values={(id,m):mean(look[(id,cl,m)]['mean_f1'] for cl in cls)
                for id,cls in grouped.items() for m in methods}
        units=sorted(grouped)
        get=lambda item,m:values[(item,m)]
    else:
        units=keys
        get=lambda item,m:look[(*item,m)]['mean_f1']
    if len(methods)<2: raise ValueError('at least 2 methods')
    fr=friedmanchisquare(*[[get(u,m) for u in units] for m in methods]) if len(methods) >= 3 else None
    first='MoRO-G'
    out=[]
    for m in methods:
        if m==first:continue
        diff=[get(u,first)-get(u,m) for u in units]
        meaningful=[x for x in diff if abs(x)>1e-12]
        w=sum(x>1e-12 for x in diff);t=len(diff)-len(meaningful);l=sum(x<-1e-12 for x in diff)
        # Two-sided Wilcoxon using SciPy's standard zero_method='wilcox'.
        # Reported p-values are tied to exact float precision from CSV.
        p=wilcoxon(diff,alternative='two-sided',zero_method='wilcox').pvalue if meaningful else 1.0
        ranked=rankdata([abs(x) for x in meaningful],method='average')
        positive=sum(rank for rank,x in zip(ranked,meaningful) if x>0)
        negative=sum(rank for rank,x in zip(ranked,meaningful) if x<0)
        denom=positive+negative
        out.append({'unit':unit,'comparator':m,'n_units':len(units),
                    'delta_f1':mean(diff),'wins':w,'ties':t,'losses':l,
                    'wilcoxon_p':p,'rank_biserial':((positive-negative)/denom if denom else 0.)})
    adjusted=holm_adjust([r['wilcoxon_p'] for r in out])
    for r,a in zip(out,adjusted):r['holm_p']=a
    out.sort(key=lambda r:r['holm_p'])
    return {'unit':unit,'n_units':len(units),'n_methods':len(methods),
            'friedman_chi2':(fr.statistic if fr is not None else ''),'friedman_p':(fr.pvalue if fr is not None else '')},out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path,default=Path('/mnt/data'))
    p.add_argument('--output-dir',type=Path,default=Path('/mnt/data/MoRO_Unified_Analysis_2026'))
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    # Refuse silent overwrites of finished analytical results.
    for name in ['matched_block_metrics.csv','scope_method_summary.csv','scope_top2.csv','pairwise_moro_g.csv','friedman_tests.csv','audit.json']:
        if (a.output_dir/name).exists():raise FileExistsError(a.output_dir/name)
    data,sources,ignored=load_data(a.input_dir)
    all_blocks=[];all_summaries=[];all_top2=[];all_pair=[];all_tests=[]
    scopes=[('numeric_30_old_plus_sota4',SOTA_IDS,('LR','LinearSVC','RF'),M0+F4),
            ('binary_18_old_plus_recent3_plus_sota4',BIN_IDS,('LR','LinearSVC','RF'),M0+M3+F4),
            ('ugo_12_matched',BIN_IDS,('LR','RF'),('MoRO-G','UGO'))]
    for scope,ids,classes,methods in scopes:
        keys,block,summary,top2,look=summarize_scope(data,scope,ids,classes,methods)
        all_blocks.extend(block);all_summaries.extend(summary);all_top2.extend(top2)
        for unit in ['dataset_classifier','dataset']:
            t,paired=inferential(keys,look,methods,unit=unit)
            t['scope']=scope;all_tests.append(t)
            for r in paired:r['scope']=scope
            all_pair.extend(paired)
    csvwrite(a.output_dir/'matched_block_metrics.csv',all_blocks,
             ['scope','openml_id','dataset','classifier','method','mean_f1','mean_accuracy','mean_ap','fold_std_f1','min_fold_f1','rank','n_folds','source'])
    csvwrite(a.output_dir/'scope_method_summary.csv',all_summaries,
             ['scope','method','blocks','folds','mean_f1','mean_accuracy','mean_ap','mean_rank','mean_fold_std_f1','mean_min_fold_f1'])
    csvwrite(a.output_dir/'scope_top2.csv',all_top2,
             ['scope','dataset','openml_id','classifier','position','method','mean_f1','mean_accuracy','mean_ap'])
    csvwrite(a.output_dir/'pairwise_moro_g.csv',all_pair,
             ['scope','unit','comparator','n_units','delta_f1','wins','ties','losses','wilcoxon_p','holm_p','rank_biserial'])
    csvwrite(a.output_dir/'friedman_tests.csv',all_tests,
             ['scope','unit','n_units','n_methods','friedman_chi2','friedman_p'])
    audit={'input_files':{'historical':'results_raw_folds(20260903-202647).csv',
                          'recent3':'recent3_resmote_raw_folds.csv','sota5':'sota5_raw_folds(3).csv'},
           'successful_records':dict(sources),
           'ignored':{f'{a}/{b}':n for (a,b),n in ignored.items()},
           'output_scopes':[{'name':s,'dataset_count':len(ids),'classifiers':list(cls),'methods':list(methods)} for s,ids,cls,methods in scopes],
           'notes':['Method ranks are recalculated within each matched scope and cannot be compared across scopes.',
                    'Fold-level standard deviations use sample std (ddof=1).',
                    'UGO is not included in full-coverage numeric_30 or binary_18 rank families.',
                    'Any old ranking change reflects an expanded comparator family, not a change in historical F1.',
                    'Runtime values are excluded because Python sampler-only and R subprocess wall clock are not equivalent.',
                    'Distribution of synthetic feature values and competing-method hyperparameter sweeps are not present in current CSV data.']}
    (a.output_dir/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    print('SUCCESS', json.dumps({'records':sources,'scopes':[(x['scope'],x['unit'],x['friedman_p']) for x in all_tests]},default=str))
    for r in all_summaries:
        if r['scope'] in ('numeric_30_old_plus_sota4','ugo_12_matched') and r['method'] in ('MoRO-G',*F4,'UGO'):
            print(r['scope'],r['method'],round(r['mean_f1'],6),round(r['mean_fold_std_f1'],6),round(r['mean_min_fold_f1'],6))

if __name__=='__main__':main()
