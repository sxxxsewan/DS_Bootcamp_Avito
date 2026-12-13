"""E02-A: fixed T2 raw versus IDCG-normalized regression."""
import os, sys
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
V4 = Path(__file__).resolve().parents[1]
ROOT = V4.parent
RUN = V4 / 'runs' / 'E02A' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
(RUN / 'tmp').mkdir()
for v in ('TMPDIR', 'TMP', 'TEMP'): os.environ[v] = str(RUN / 'tmp')
for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, str(V4))
import gc, json, time, resource, traceback
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor, CatBoostRanker, Pool
from core.champion import fit_idf, transform
from core.evaluation import evaluate, align, validate_keys, LABELS
from core.bootstrap import compare
from core.folds import check_grouping

START = time.monotonic()
checks = {}
params = dict(loss_function='RMSE', iterations=900, depth=7, learning_rate=0.05, l2_leaf_reg=5.0, random_seed=42, task_type='CPU', thread_count=4, allow_writing_files=False, use_best_model=False, verbose=False)
class Blocked(Exception): pass
def check(name, value):
    checks[name] = bool(value)
    if not value: raise ValueError('Check failed: ' + name)
def dump(name, obj):
    with (RUN / name).open('x') as f: json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')
def memory(phase, required):
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            for p in (leaf, *leaf.parents):
                limit, current = p / 'memory.max', p / 'memory.current'
                if limit.is_file() and current.is_file() and limit.read_text().strip() != 'max':
                    available = min(available, max(0, int(limit.read_text()) - int(current.read_text())))
    gib = available / 2**30
    checks.setdefault('memory', []).append(dict(phase=phase, available_gib=gib, required_gib=required))
    print(phase, 'available GiB', round(gib, 2), flush=True)
    if gib < required: raise Blocked(f'{phase}: {gib:.2f} GiB available, {required:.2f} GiB required')
def normalize(ids, y):
    frame = pd.DataFrame({'id': ids, 'y': np.asarray(y, dtype=np.float64)})
    ordered = frame.sort_values(['id', 'y'], ascending=[True, False], kind='stable')
    pos = ordered.groupby('id', sort=False).cumcount().to_numpy()
    top = pos < 10
    ideal = (ordered.loc[top, 'y'].to_numpy() / np.log2(pos[top] + 2))
    sums = pd.Series(ideal, index=ordered.loc[top, 'id'].to_numpy()).groupby(level=0, sort=False).sum()
    den = frame.id.map(sums).to_numpy()
    return np.divide(frame.y.to_numpy(), den, out=np.zeros(len(frame)), where=den > 0), den

def main():
    for y in ([0,0,0],[1,0,0],[3,0,0],[1,1,0],[3,1,0],[3,3,0],[1]*12,[0,3,0,1]):
        z,d = normalize(['q']*len(y), y)
        expected = sum(v / np.log2(i+2) for i,v in enumerate(sorted(y, reverse=True)[:10]))
        check('synthetic_'+str(y), np.allclose(d, expected, atol=1e-12, rtol=0) and np.allclose(z, np.array(y)/expected if expected else np.zeros(len(y)), atol=1e-12, rtol=0))
    base = V4 / 'runs/E00/20261213T140339Z-3fe235f7'
    champion = CatBoostRanker().load_model(str(base / 'T2_champion.cbm'))
    names = champion.feature_names_
    check('champion_feature_schema', len(names)==55 and len(set(names))==55 and not champion.get_cat_feature_indices())
    del champion
    memory('feature construction', 4.5)
    types = {x:'float64' for x in names[:16]} | {'search_id':'str','item_id':'str','day':'int8','target':'int8','query':'str','title':'str'}
    parts=[]
    for part in pd.read_csv(ROOT/'data/train.csv', usecols=['search_id','item_id']+names[:16]+['query','title','target'], dtype=types, chunksize=100000):
        parts.append(part.loc[part.day.isin([0,1,2])].copy())
    raw=pd.concat(parts, ignore_index=True); del parts, part
    train=raw.loc[raw.day.isin([0,1])].sort_values('search_id',kind='stable')
    valid=raw.loc[raw.day.eq(2)].sort_values('search_id',kind='stable'); del raw; gc.collect()
    check('split_days', train.day.isin([0,1]).all() and valid.day.eq(2).all())
    validate_keys(train); validate_keys(valid); checks['unique_candidate_keys']=True
    check('disjoint_searches', not set(train.search_id).intersection(valid.search_id))
    check_grouping(train); check_grouping(valid); checks['grouping_contiguous']=True
    checks['complete_searches'] = 'All rows from selected days retained; search IDs checked disjoint across selected splits.'
    check('validation_size',len(valid)==618995 and valid.search_id.nunique()==18349)
    labels=valid[LABELS].copy()
    frozen=pd.read_csv(base/'T2_oof.csv.gz', dtype={'search_id':'str','item_id':'str','day':'int8','target':'int8'},keep_default_na=False,float_precision='round_trip')
    baseline, basegroups=evaluate(labels,frozen)
    check('champion_control', abs(baseline['ndcg']-0.301110)<=0.000001 and baseline['evaluated_groups']==5958)
    print('Champion', baseline, flush=True)
    y=train.target.to_numpy(dtype=np.float64); z,den=normalize(train.search_id.to_numpy(),y)
    poscount=pd.Series(y>0).groupby(train.search_id.to_numpy(),sort=False).transform('sum').to_numpy()
    check('target_domain',np.isin(y,[0,1,3]).all())
    check('normalized_finite_range',np.isfinite(z).all() and (z>=0).all() and (z<=1+1e-12).all())
    check('positive_and_zero_alignment',np.array_equal(y>0,z>0) and (z[y==0]==0).all())
    check('single_positive_normalized_one',np.allclose(z[(poscount==1)&(y>0)],1,atol=1e-12,rtol=0))
    zz, zd=normalize(train.search_id.to_numpy(),z)
    check('positive_normalized_ideal_one',np.allclose(zd[den>0],1,atol=1e-12,rtol=0))
    check('zero_searches_retained', (z[den==0]==0).all())
    perden=pd.DataFrame({'id':train.search_id.to_numpy(),'den':den}).drop_duplicates('id').den
    stats=dict(training_rows=len(y),training_searches=len(perden),all_zero_training_searches=int((perden==0).sum()),positive_training_searches=int((perden>0).sum()),positive_candidates=int((y>0).sum()),raw_mean=float(y.mean()),raw_std=float(y.std()),normalized_mean=float(z.mean()),normalized_std=float(z.std()),normalized_positive_mean=float(z[z>0].mean()),normalized_positive_quantiles={str(q):float(np.quantile(z[z>0],q)) for q in [0,.25,.5,.75,.9,.95,.99,1]},training_idcg_summary={str(q):float(perden.quantile(q)) for q in [0,.25,.5,.75,.9,.95,.99,1]})
    dump('target_statistics.json',stats)
    del zz,zd,den,poscount,perden; gc.collect()
    fitted=fit_idf(train[['query','title']])
    x=transform(train.drop(columns='target'),fitted,names)
    del train; gc.collect()
    xv=transform(valid.drop(columns='target'),fitted,names)
    del valid,fitted; gc.collect()
    modelparams={'catboost_version':catboost.__version__,'requested':params,'models':{}}
    preds={'Champion':frozen}; metrics={'Champion':baseline}; groups={'Champion':basegroups}
    for name, response in [('R_RAW',y),('R_NORM',z)]:
        memory(name+' fitting',4.0)
        pool=Pool(x,label=response,thread_count=4)
        model=CatBoostRegressor(**params); t=time.monotonic(); print('Training',name,flush=True)
        model.fit(pool); elapsed=time.monotonic()-t
        check(name+'_model_schema',model.tree_count_==900 and model.feature_names_==names and not model.get_cat_feature_indices())
        modelparams['models'][name]={'effective':model.get_all_params(),'training_seconds':elapsed,'tree_count':model.tree_count_}
        path=RUN/(name+'.cbm')
        with path.open('xb'): pass
        model.save_model(str(path))
        pred=labels.assign(score=model.predict(xv,thread_count=4))
        align(labels,pred); align(frozen,pred)
        pred.to_csv(RUN/(name+'_T2_oof.csv.gz'),index=False,mode='x',float_format='%.17g')
        metrics[name],groups[name]=evaluate(labels,pred)
        check(name+'_evaluated_searches',groups[name].dropna(subset=['ndcg']).index.equals(basegroups.dropna(subset=['ndcg']).index))
        preds[name]=pred
        del pool,model; gc.collect()
        print(name,metrics[name], 'seconds',elapsed,flush=True)
    dump('model_parameters.json',modelparams)
    pd.DataFrame([{'model':k,'ndcg':v['ndcg'],'delta_vs_champion':v['ndcg']-baseline['ndcg']} for k,v in metrics.items()]).to_csv(RUN/'metrics.csv',index=False,mode='x')
    rows=[]
    for a,b in [('Champion','R_RAW'),('Champion','R_NORM'),('R_RAW','R_NORM')]:
        result,_=compare(labels,preds[a],preds[b],repetitions=10000,seed=42)
        rows.append(dict(comparison=b+' minus '+a,baseline_ndcg=result['baseline'],challenger_ndcg=result['challenger'],delta=result['delta'],ci_lower=result['ci95'][0],ci_upper=result['ci95'][1],improved=result['improved'],degraded=result['degraded'],unchanged=result['unchanged']))
    pd.DataFrame(rows).to_csv(RUN/'paired_comparisons.csv',index=False,mode='x')
    positives=labels.target.gt(0).groupby(labels.search_id).sum()
    segments=[]
    for name,mask in [('SINGLE_POSITIVE',positives==1),('MULTIPLE_POSITIVES',positives>=2)]:
        ids=positives.index[mask]; vals={k:g.loc[g.index.intersection(ids),'ndcg'].dropna() for k,g in groups.items()}
        row={'segment':name,'evaluated_searches':len(vals['Champion'])}
        for k,v in vals.items(): row[k+'_ndcg']=v.mean(); row[k+'_zero_rate']=v.eq(0).mean()
        row['R_NORM_minus_R_RAW']=row['R_NORM_ndcg']-row['R_RAW_ndcg']; row['R_NORM_minus_Champion']=row['R_NORM_ndcg']-row['Champion_ndcg']; segments.append(row)
    check('segment_partition',sum(s['evaluated_searches'] for s in segments)==5958)
    pd.DataFrame(segments).to_csv(RUN/'segment_metrics.csv',index=False,mode='x')
    checks['status']='PASS'
    return metrics,rows,segments,stats,modelparams

if __name__=='__main__':
    print('Run:',RUN,flush=True)
    try:
        result=main()
    except Exception as exc:
        checks['status']='BLOCKED' if isinstance(exc,Blocked) else 'FAIL'; checks['reason']=str(exc); traceback.print_exc(); result=None
    checks['runtime_seconds']=time.monotonic()-START
    checks['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    dump('validation_checks.json',checks)
    with (RUN/'REPORT.md').open('x') as f:
        f.write('# E02-A\n\nStatus: '+checks['status']+'\n\n')
        if result:
            for title,table in zip(['Metrics','Paired comparisons','Segments','Target statistics','Model parameters'],result): f.write('## '+title+'\n\n```json\n'+json.dumps(table,indent=2,default=str)+'\n```\n\n')
        f.write('## Validation and resources\n\n```json\n'+json.dumps(checks,indent=2)+'\n```\n')
    print(checks['status'],RUN,flush=True)
    sys.exit({'PASS':0,'FAIL':1,'BLOCKED':2}[checks['status']])
