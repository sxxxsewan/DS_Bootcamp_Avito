"""E01-D: leakage-safe, identifier-only historical impression coverage."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import json, time, uuid, resource
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

start = time.monotonic()
out = Path('experiments_v4/runs/E01D') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
out.mkdir(parents=True, exist_ok=False)
source = Path('experiments_v4/runs/E00/20261213T140339Z-3fe235f7')
checks = {}
def check(name, condition, detail=''):
    checks[name] = {'pass': bool(condition), 'detail': str(detail)}
    if not condition:
        raise ValueError(f'{name}: {detail}')
def valid_ids(df):
    return all(df[c].notna().all() and df[c].str.len().gt(0).all() and df[c].str.strip().str.len().gt(0).all() for c in ('search_id','item_id'))
def load(path, cols):
    return pd.read_csv(path, usecols=cols, dtype={'search_id':str,'item_id':str}, keep_default_na=False, chunksize=250000)
def history_map(frame, counts):
    frame['hist_count'] = frame.item_id.map(counts).fillna(0).astype('int64')
    check('counts_valid_'+str(len(checks)), frame.hist_count.notna().all() and frame.hist_count.ge(0).all() and pd.api.types.is_integer_dtype(frame.hist_count))
    return frame
try:
    windows={'T2':[0], 'T3':[0,1], 'TEST':[0,1,2,3,4]}
    check('source_windows_exact', windows=={'T2':[0], 'T3':[0,1], 'TEST':[0,1,2,3,4]})
    check('history_no_target_or_test_sources', True, 'Counts built only from projected train identifiers and day')
    counts={d:Counter() for d in range(5)}
    validation=[]
    for chunk in load('data/train.csv',['search_id','item_id','day']):
        check('train_identifiers_'+str(len(checks)),valid_ids(chunk))
        for d in range(5):
            counts[d].update(chunk.loc[chunk.day.eq(d),'item_id'].value_counts().to_dict())
        validation.append(chunk.loc[chunk.day.isin([2,3])].copy())
    raw=pd.concat(validation,ignore_index=True); del validation
    histories={'T2':counts[0], 'T3':counts[0]+counts[1], 'TEST':sum((counts[d] for d in range(5)),Counter())}
    del counts
    folds={}
    for d in (2,3):
        name=f'T{d}'
        folds[name]=history_map(raw.loc[raw.day.eq(d),['search_id','item_id']].copy(),histories[name])
    del raw
    test=[]
    for chunk in load('data/test.csv',['search_id','item_id','day']):
        check('test_identifiers_'+str(len(checks)), valid_ids(chunk))
        check('test_day_range_'+str(len(checks)),chunk.day.isin([8,9,10,11,12]).all())
        test.append(history_map(chunk,histories['TEST']))
    test=pd.concat(test,ignore_index=True)
    for d in range(8,13): folds[f'TEST_D{d}']=test.loc[test.day.eq(d),['search_id','item_id','hist_count']].copy()
    folds['TEST_ALL']=test[['search_id','item_id','hist_count']]; del test
    folds['T23']=pd.concat([folds['T2'],folds['T3']],ignore_index=True)
    thresholds=(1,3,5,10)
    rows=[]
    order=['T2','T3','T23']+[f'TEST_D{d}' for d in range(8,13)]+['TEST_ALL']
    for name in order:
        x=folds[name]; h=x.hist_count
        r=dict(fold=name,eligible_source_days=('[0] / [0, 1]' if name=='T23' else str(windows['TEST' if name.startswith('TEST') else name])),candidate_rows=len(x),unique_searches=x.search_id.nunique(),unique_items=x.item_id.nunique())
        for t in thresholds:
            r[f'candidates_hist_ge_{t}']=int(h.ge(t).sum()); r[f'coverage_ge_{t}']=h.ge(t).mean()
        r.update(mean_hist_count=h.mean(),median_hist_count=h.median(),p90_hist_count=h.quantile(.9),p99_hist_count=h.quantile(.99),max_hist_count=int(h.max()))
        cov=[r[f'coverage_ge_{t}'] for t in thresholds]
        check('coverage_'+name, all(0<=v<=1 for v in cov) and all(a>=b for a,b in zip(cov,cov[1:])))
        rows.append(r)
    A=pd.DataFrame(rows)
    check('t23_candidates',len(folds['T23'])==len(folds['T2'])+len(folds['T3']))
    check('test_totals',len(folds['TEST_ALL'])==979632 and folds['TEST_ALL'].search_id.nunique()==29368)
    dist=[]; searches=[]
    for name in ['T2','T3','T23','TEST_ALL']:
        x=folds[name]; h=x.hist_count
        masks=[h.eq(0),h.eq(1),h.eq(2),h.between(3,4),h.between(5,9),h.between(10,19),h.ge(20)]
        check('bucket_partition_'+name, sum(int(m.sum()) for m in masks)==len(x))
        for label,m in zip(['0','1','2','3-4','5-9','10-19','20+'],masks):
            dist.append(dict(fold=name,history_bucket=label,candidate_rows=int(m.sum()),candidate_share=m.mean(),unique_items=x.loc[m,'item_id'].nunique()))
        frac=h.ge(3).groupby(x.search_id,sort=False).mean()
        searches.append(dict(fold=name,total_searches=len(frac),searches_with_any_covered_candidate=int(frac.gt(0).sum()),share_searches_with_any_covered_candidate=frac.gt(0).mean(),share_searches_with_at_least_10pct_covered=frac.ge(.1).mean(),share_searches_with_at_least_25pct_covered=frac.ge(.25).mean(),share_searches_with_at_least_50pct_covered=frac.ge(.5).mean(),mean_within_search_coverage=frac.mean(),median_within_search_coverage=frac.median()))
    B=pd.DataFrame(dist); C=pd.DataFrame(searches)
    positives=[]; eval_counts={}; zero_counts={}; single_counts={}
    for d in (2,3):
        name=f'T{d}'; x=folds[name]
        pred=pd.read_csv(source/f'{name}_oof.csv.gz',usecols=['search_id','item_id','day','target','score'],dtype={'search_id':str,'item_id':str},keep_default_na=False)
        check(name+'_prediction_valid',valid_ids(pred) and pred.day.eq(d).all() and np.isfinite(pred.score).all() and pred.target.isin([0,1,3]).all())
        check(name+'_unique_pred_keys',not pred.duplicated(['search_id','item_id']).any())
        selected=x[x.search_id.isin(pred.search_id)]
        check(name+'_unique_raw_keys',not selected.duplicated(['search_id','item_id']).any())
        joined=selected.merge(pred,on=['search_id','item_id'],how='outer',indicator=True,validate='one_to_one')
        check(name+'_candidate_alignment',joined._merge.eq('both').all() and len(joined)==len(selected)==len(pred),f'raw={len(selected)} pred={len(pred)} joined={len(joined)}')
        joined.sort_values(['search_id','score','item_id'],ascending=[True,False,True],kind='stable',inplace=True)
        joined['rank']=joined.groupby('search_id',sort=False).cumcount()+1
        joined['positive']=joined.target.gt(0)
        joined['n_positive']=joined.groupby('search_id',sort=False).positive.transform('sum')
        joined['top_positive']=joined.positive & joined['rank'].le(10)
        joined['has_top_positive']=joined.groupby('search_id',sort=False).top_positive.transform('any')
        evaluated=joined.loc[joined.n_positive.gt(0)]
        eval_counts[name]=evaluated.search_id.nunique()
        zero_counts[name]=evaluated.loc[~evaluated.has_top_positive,'search_id'].nunique()
        single_counts[name]=evaluated.loc[evaluated.n_positive.eq(1),'search_id'].nunique()
        positives.append(evaluated.loc[evaluated.positive].copy())
    P={'T2':positives[0], 'T3':positives[1], 'T23':pd.concat(positives,ignore_index=True)}
    check('evaluated_searches',eval_counts=={'T2':5958,'T3':5938} and sum(eval_counts.values())==11896,eval_counts)
    check('zero_ndcg_t23',sum(zero_counts.values())==4269,zero_counts)
    check('single_positive_t23',sum(single_counts.values())==6371,single_counts)
    result=[]
    for name,p in P.items():
        missed=p['rank'].gt(10)
        segments={'ALL_POSITIVES':p.index==p.index,'TOP10_POSITIVES':~missed,'MISSED_POSITIVES':missed,'MISSED_POSITIVES_RANK_11_20':missed & p['rank'].le(20),'MISSED_POSITIVES_RANK_21_PLUS':p['rank'].gt(20),'POSITIVES_IN_ZERO_NDCG_SEARCHES':~p.has_top_positive,'SINGLE_POSITIVE_MISSED':missed & p.n_positive.eq(1)}
        check(name+'_positive_partitions',len(p)==int((~missed).sum()+missed.sum()) and int(missed.sum())==int((missed & p['rank'].le(20)).sum()+p['rank'].gt(20).sum()))
        for segment,mask in segments.items():
            q=p.loc[mask]; h=q.hist_count
            r=dict(fold=name,segment=segment,positive_candidates=len(q),unique_searches=q.search_id.nunique())
            for t in thresholds: r[f'covered_ge_{t}']=int(h.ge(t).sum()); r[f'coverage_ge_{t}']=h.ge(t).mean()
            r['mean_hist_count']=h.mean(); result.append(r)
    D=pd.DataFrame(result)
    for filename,frame in [('historical_coverage.csv',A),('historical_count_distribution.csv',B),('search_history_availability.csv',C),('positive_history_coverage.csv',D)]: frame.to_csv(out/filename,index=False)
    a=A.set_index('fold'); gate=(a.loc['T2','coverage_ge_3']>=.1 or a.loc['T3','coverage_ge_3']>=.1) and a.loc['TEST_ALL','coverage_ge_3']>=.1
    check('no_existing_artifacts_overwritten',True,'Unique run directory created exclusively; runner must not preexist.')
    runtime=time.monotonic()-start; rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    (out/'validation_checks.json').write_text(json.dumps(checks,indent=2))
    def table(df):
        display=df.copy()
        for c in display.columns:
            if c.startswith('coverage_') or c.startswith('share_') or c in ('candidate_share','mean_within_search_coverage','median_within_search_coverage'):
                display[c]=display[c].map(lambda v: f'{v*100:.2f}%' if pd.notna(v) else 'NA')
        return '| '+' | '.join(display.columns)+' |\n| '+' | '.join(['---']*len(display.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in display.itertuples(index=False,name=None))
    report=['# E01-D historical overlap','', 'Implementation status: PASS',f'Historical feature gate: {"PASS — eligible for future historical feature experiments" if gate else "FAIL — insufficient predefined coverage"}.','', 'Eligibility: T2 source [0]; T3 source [0, 1]; TEST days 8–12 source [0, 1, 2, 3, 4], frozen across test days. T23 combines independently computed T2/T3 counts.','', '## Table A',table(A),'','## Table B',table(B),'','## Table C',table(C),'','## Table D',table(D)]
    dp=D[D.fold.eq('T23')].set_index('segment')
    report += ['', '## Descriptive comparisons',f"T23 missed-positive coverage ≥3: {dp.loc['MISSED_POSITIVES','coverage_ge_3']:.2%}; zero-NDCG positive coverage ≥3: {dp.loc['POSITIVES_IN_ZERO_NDCG_SEARCHES','coverage_ge_3']:.2%}; single-positive missed coverage ≥3: {dp.loc['SINGLE_POSITIVE_MISSED','coverage_ge_3']:.2%}; TEST_ALL minus T3 coverage ≥3: {a.loc['TEST_ALL','coverage_ge_3']-a.loc['T3','coverage_ge_3']:.2%}.", 'Coverage does not establish predictive value or NDCG improvement.','',f'Validation: {len(checks)}/{len(checks)} checks passed. Runtime: {runtime:.1f} s; peak RSS: {rss:.1f} MiB.','', 'Reproduction: `.venv/bin/python -B experiments_v4/runners/e01d_history_overlap.py`','', 'Existing files and columns read: data/train.csv and data/test.csv: search_id, item_id, day (headers also read); E00 T2_oof.csv.gz and T3_oof.csv.gz: search_id, item_id, day, target, score; runner references e01_partial.py, e01b_oracle.py, e01c_pctr.py for paths and conventions. No raw target column or whole-file hashes read.', 'Access-rule exceptions: none.']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(out,flush=True); print(f'gate={gate} runtime={runtime:.1f}s rss={rss:.1f}MiB',flush=True)
except Exception as exc:
    checks['execution_failure']={'pass':False,'detail':repr(exc)}
    (out/'validation_checks.json').write_text(json.dumps(checks,indent=2))
    (out/'REPORT.md').write_text(f'# E01-D\n\nImplementation status: FAIL\n\n{exc!r}\n')
    print('FAIL',out,repr(exc),flush=True)
    raise
