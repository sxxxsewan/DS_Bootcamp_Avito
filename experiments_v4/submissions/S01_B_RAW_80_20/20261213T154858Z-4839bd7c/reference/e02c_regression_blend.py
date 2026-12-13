import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k] = '1'
import sys, time, uuid, json, resource
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path('experiments_v4').resolve()))
import numpy as np
import pandas as pd
from core.evaluation import evaluate, align, ranking
from core.bootstrap import compare

start = time.monotonic()
run = Path('experiments_v4/runs/E02C') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
run.mkdir(parents=True, exist_ok=False)
for k in ('TMPDIR', 'TMP', 'TEMP'): os.environ[k] = str(run.resolve())
checks = {'independently_verified': {}, 'structural_guarantees': {'fixed_weights': '0.8 Champion + 0.2 one regression model', 'normalization': 'per complete search, population standard deviation, no labels', 'bootstrap': 'core.bootstrap.compare once per comparison, stratified by day', 'no_training_or_other_inputs': True}}
def check(name, condition, details=True):
    checks['independently_verified'][name] = {'pass': bool(condition), 'details': details}
    if not condition: raise ValueError('Validation failed: ' + name)
def read(path):
    return pd.read_csv(path, dtype={'search_id':str,'item_id':str,'day':'int64','target':'int64','score':'float64'}, float_precision='round_trip', keep_default_na=False)
paths = {
'T2': ['experiments_v4/runs/E00/20261213T140339Z-3fe235f7/T2_oof.csv.gz','experiments_v4/runs/E02A/20261213T145558Z-be08f3aa/R_RAW_T2_oof.csv.gz','experiments_v4/runs/E02A/20261213T145558Z-be08f3aa/R_NORM_T2_oof.csv.gz'],
'T3': ['experiments_v4/runs/E00/20261213T140339Z-3fe235f7/T3_oof.csv.gz','experiments_v4/runs/E02B/20261213T150636Z-8a488256/R_RAW_T3_oof.csv.gz','experiments_v4/runs/E02B/20261213T150636Z-8a488256/R_NORM_T3_oof.csv.gz']}
models = ['Champion','R_RAW','R_NORM','B_RAW','B_NORM']
expected = {'T2':(618995,18349,5958),'T3':(628634,18301,5938),'T23':(1247629,36650,11896)}
controls = {'Champion':[.301110,.290715,.295921],'R_RAW':[.297885,.288316,.293108],'R_NORM':[.299466,.287641,.293564]}
try:
    frames={}; searches={}; results={}
    for fold, filenames in paths.items():
        base=read(filenames[0]); labels=base[['search_id','item_id','day','target']]
        aligned=align(labels,base)
        frame=aligned.rename(columns={'score':'Champion'})
        for model,path in zip(models[1:3],filenames[1:]):
            other=read(path); joined=align(labels,other)
            check(f'{fold}_{model}_key_label_day_alignment', joined[['search_id','item_id','day','target']].equals(frame[['search_id','item_id','day','target']]))
            frame[model]=joined.score.to_numpy(); del other,joined
        check(f'{fold}_champion_keys_labels_scores', True)
        searches[fold]=set(frame.search_id.unique()); frames[fold]=frame
        del base,labels,aligned
    check('disjoint_searches', searches['T2'].isdisjoint(searches['T3']))
    frames['T23']=pd.concat([frames['T2'],frames['T3']],ignore_index=True)
    for fold,frame in frames.items():
        labels=frame[['search_id','item_id','day','target']]
        for model in models[:3]:
            summary, per=evaluate(labels,frame[['search_id','item_id',model]].rename(columns={model:'score'}))
            check(f'{fold}_{model}_counts', (summary['rows'],summary['search_groups'],summary['evaluated_groups'])==expected[fold],summary)
            check(f'{fold}_{model}_control',abs(summary['ndcg']-controls[model][['T2','T3','T23'].index(fold)])<=1e-6,summary['ndcg'])
            per=per.dropna(subset=['ndcg']); results[fold,model]=per
        check(f'{fold}_evaluated_ids_identical',all(results[fold,models[0]].index.equals(results[fold,m].index) for m in models[1:3]))
    # Build blends separately on each fold; T23 is their disjoint union.
    for fold in ('T2','T3'):
        frame=frames[fold]; zs={}
        for model in models[:3]:
            g=frame.groupby('search_id',sort=False)[model]
            mean=g.transform('mean'); std=g.transform('std',ddof=0).fillna(0)
            z=(frame[model]-mean)/std.clip(lower=1e-8)
            z= z.mask(std.eq(0),0.0)
            check(f'{fold}_{model}_normalized_finite_and_constant',np.isfinite(z).all() and z[std.eq(0)].eq(0).all(),{'constant_searches':int(frame.loc[std.eq(0),'search_id'].nunique())})
            # Sorting by original score makes any reversed normalized score observable.
            order=pd.DataFrame({'search_id':frame.search_id,'score':frame[model],'z':z}).sort_values(['search_id','score'])
            check(f'{fold}_{model}_normalization_order',not (order.groupby('search_id',sort=False).z.diff().dropna() < 0).any())
            zs[model]=z
        frame['B_RAW']=.8*zs['Champion']+.2*zs['R_RAW']; frame['B_NORM']=.8*zs['Champion']+.2*zs['R_NORM']
        check(f'{fold}_blend_finite_aligned',np.isfinite(frame[['B_RAW','B_NORM']].to_numpy()).all() and len(frame)==expected[fold][0])
    del frames['T23']; frames['T23']=pd.concat([frames['T2'],frames['T3']],ignore_index=True)
    for fold,frame in frames.items():
        labels=frame[['search_id','item_id','day','target']]
        for model in models[3:]:
            summary,per=evaluate(labels,frame[['search_id','item_id',model]].rename(columns={model:'score'}))
            per=per.dropna(subset=['ndcg']); results[fold,model]=per
            check(f'{fold}_{model}_evaluated_ids',per.index.equals(results[fold,'Champion'].index))
    metrics=[]
    for fold in frames:
        champ=results[fold,'Champion'].ndcg.mean()
        for model in models:
            v=results[fold,model].ndcg; metrics.append(dict(fold=fold,model=model,evaluated_searches=len(v),ndcg=v.mean(),delta_vs_champion=v.mean()-champ,zero_ndcg_searches=int(v.eq(0).sum()),zero_ndcg_rate=v.eq(0).mean()))
    metrics=pd.DataFrame(metrics)
    comparisons=[]; frame=frames['T23']; labels=frame[['search_id','item_id','day','target']]
    days={fold:sorted(frames[fold].day.unique().tolist()) for fold in ('T2','T3')}
    check('fold_days_unique_and_disjoint',len(days['T2'])==1 and len(days['T3'])==1 and days['T2'][0]!=days['T3'][0],days)
    for baseline,challenger in [('Champion','B_NORM'),('Champion','B_RAW'),('B_RAW','B_NORM')]:
        def pred(m): return frame[['search_id','item_id',m]].rename(columns={m:'score'})
        result,_=compare(labels,pred(baseline),pred(challenger),repetitions=10000,seed=42)
        for fold in ('T2','T3','T23'):
            r=result if fold=='T23' else result['by_day'][str(days[fold][0])]
            check(f'bootstrap_{baseline}_{challenger}_{fold}_partition',r['improved']+r['degraded']+r['unchanged']==expected[fold][2])
            comparisons.append(dict(fold=fold,baseline=baseline,challenger=challenger,baseline_ndcg=r['baseline'],challenger_ndcg=r['challenger'],signed_delta=r['delta'],ci_lower=r['ci95'][0],ci_upper=r['ci95'][1],improved_searches=r['improved'],degraded_searches=r['degraded'],unchanged_searches=r['unchanged']))
    check('nine_comparison_rows',len(comparisons)==9)
    complement=[]; segments=[]
    for fold,frame in frames.items():
        base=results[fold,'Champion'].ndcg; ids=base.index
        check(f'{fold}_champion_zero_count',fold!='T23' or base.eq(0).sum()==4269,int(base.eq(0).sum()))
        tops={}
        for model in models:
            ranked=ranking(frame[['search_id','item_id',model]].rename(columns={model:'score'}))
            top=ranked[ranked.groupby('search_id',sort=False).cumcount()<10]
            tops[model]=top.loc[top.search_id.isin(ids),['search_id','item_id']]
        counts=tops['Champion'].groupby('search_id').size().reindex(ids)
        for model in models[1:]:
            alt=results[fold,model].ndcg
            overlap=tops['Champion'].merge(tops[model],on=['search_id','item_id']).groupby('search_id').size().reindex(ids,fill_value=0)/counts
            cz=base.eq(0); az=alt.eq(0); recovered=int((cz & ~az).sum()); new=int((~cz & az).sum()); bothz=int((cz & az).sum()); bothp=int((~cz & ~az).sum())
            check(f'{fold}_{model}_zero_partition_overlap',recovered+new+bothz+bothp==len(ids) and int(az.sum())==int(cz.sum())-recovered+new and overlap.between(0,1).all())
            complement.append(dict(fold=fold,alternative_model=model,mean_top10_overlap=overlap.mean(),champion_zero_searches=int(cz.sum()),recovered_zero_searches=recovered,recovered_share_of_champion_zeros=recovered/int(cz.sum()),new_zero_searches=new,new_zero_share_of_champion_positive_searches=new/int((~cz).sum()),net_zero_reduction=recovered-new,both_zero_searches=bothz,both_positive_searches=bothp))
        positives=frame.target.gt(0).groupby(frame.search_id).sum().reindex(ids)
        for segment,mask in [('SINGLE_POSITIVE',positives.eq(1)),('MULTIPLE_POSITIVES',positives.ge(2))]:
            required={'T2':[3172,2786],'T3':[3199,2739],'T23':[6371,5525]}[fold][0 if segment=='SINGLE_POSITIVE' else 1]
            check(f'{fold}_{segment}_count',int(mask.sum())==required,int(mask.sum()))
            row={'fold':fold,'segment':segment,'evaluated_searches':int(mask.sum())}
            for model in ('Champion','B_RAW','B_NORM'):
                v=results[fold,model].ndcg[mask]; row[model+'_ndcg']=v.mean(); row[model+'_zero_ndcg_rate']=v.eq(0).mean()
            for model in ('B_RAW','B_NORM'): row[model+'_minus_Champion']=row[model+'_ndcg']-row['Champion_ndcg']
            segments.append(row)
    for name,data in [('metrics.csv',metrics),('paired_comparisons.csv',pd.DataFrame(comparisons)),('complementarity.csv',pd.DataFrame(complement)),('segment_metrics.csv',pd.DataFrame(segments))]: data.to_csv(run/name,index=False,mode='x')
    checks['runtime_seconds']=time.monotonic()-start; checks['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    checks['status']='PASS'
    with (run/'validation_checks.json').open('x') as f: json.dump(checks,f,indent=2)
    with (run/'REPORT.md').open('x') as f:
        f.write('# E02-C controlled regression ensemble evaluation\n\nStatus: PASS. Fixed independent within-search z-score blends; no model training or weight optimization.\n\n')
        for title,data in [('Main metrics',metrics),('Paired bootstrap',pd.DataFrame(comparisons)),('Complementarity',pd.DataFrame(complement)),('Segments',pd.DataFrame(segments))]: f.write('## '+title+'\n\n'+data.to_string(index=False)+'\n\n')
        f.write(f"Runtime: {checks['runtime_seconds']:.2f} seconds; peak RSS: {checks['peak_rss_kib']} KiB. See validation_checks.json for checks.\n")
    print('PASS',run, 'runtime',checks['runtime_seconds'],'peak_rss_kib',checks['peak_rss_kib'],flush=True)
except Exception as exc:
    checks['status']='FAIL'; checks['error']=repr(exc); checks['runtime_seconds']=time.monotonic()-start; checks['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with (run/'validation_checks.json').open('x') as f: json.dump(checks,f,indent=2)
    print('FAIL',run,repr(exc),flush=True)
    raise
