"""E02-B: temporal verification of frozen E02-A regression protocol."""
import os, sys
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
V4=Path(__file__).resolve().parents[1]; ROOT=V4.parent
RUN=V4/'runs/E02B'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
RUN.mkdir(parents=True,exist_ok=False); (RUN/'tmp').mkdir()
for v in ('TMPDIR','TMP','TEMP'): os.environ[v]=str(RUN/'tmp')
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
sys.path.insert(0,str(V4))
import gc,json,time,resource,traceback
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor,CatBoostRanker,Pool
from core.champion import fit_idf,transform
from core.evaluation import evaluate,align,validate_keys,LABELS
from core.bootstrap import compare
from core.folds import check_grouping
START=time.monotonic(); checks={}
params=dict(loss_function='RMSE',iterations=900,depth=7,learning_rate=0.05,l2_leaf_reg=5.0,random_seed=42,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
base=V4/'runs/E00/20261213T140339Z-3fe235f7'; old=V4/'runs/E02A/20261213T145558Z-be08f3aa'
class Blocked(Exception): pass
def check(name,value):
    checks[name]=bool(value)
    if not value: raise ValueError('Check failed: '+name)
def dump(name,obj):
    with (RUN/name).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def memory(phase,required):
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
            for p in (leaf,*leaf.parents):
                limit,current=p/'memory.max',p/'memory.current'
                if limit.is_file() and current.is_file() and limit.read_text().strip()!='max': available=min(available,max(0,int(limit.read_text())-int(current.read_text())))
    gib=available/2**30; checks.setdefault('memory',[]).append(dict(phase=phase,available_gib=gib,required_gib=required)); print(phase,round(gib,2),'GiB',flush=True)
    if gib<required: raise Blocked(f'{phase}: {gib:.2f} GiB available, {required:.2f} GiB required')
def normalize(ids,y):
    frame=pd.DataFrame({'id':ids,'y':np.asarray(y,dtype=np.float64)})
    ordered=frame.sort_values(['id','y'],ascending=[True,False],kind='stable'); pos=ordered.groupby('id',sort=False).cumcount().to_numpy(); top=pos<10
    ideal=ordered.loc[top,'y'].to_numpy()/np.log2(pos[top]+2)
    sums=pd.Series(ideal,index=ordered.loc[top,'id'].to_numpy()).groupby(level=0,sort=False).sum(); den=frame.id.map(sums).to_numpy()
    return np.divide(frame.y.to_numpy(),den,out=np.zeros(len(frame)),where=den>0),den
def read(path): return pd.read_csv(path,dtype={'search_id':'str','item_id':'str','day':'int8','target':'int8'},keep_default_na=False,float_precision='round_trip')
def main():
    check('frozen_requested_parameters',json.loads((old/'model_parameters.json').read_text())['requested']==params)
    for y0 in ([0,0,0],[1,0,0],[3,0,0],[1,1,0],[3,1,0],[3,3,0],[1]*12,[0,3,0,1]):
        z0,d=normalize(['q']*len(y0),y0); ideal=sum(v/np.log2(i+2) for i,v in enumerate(sorted(y0,reverse=True)[:10]))
        check('synthetic_'+str(y0),np.allclose(d,ideal,atol=1e-12,rtol=0) and np.allclose(z0,np.array(y0)/ideal if ideal else np.zeros(len(y0)),atol=1e-12,rtol=0))
    paths2={'Champion':base/'T2_oof.csv.gz','R_RAW':old/'R_RAW_T2_oof.csv.gz','R_NORM':old/'R_NORM_T2_oof.csv.gz'}
    frozen=read(paths2['Champion']); labels=frozen[LABELS]
    for name,want in [('Champion',.301110),('R_RAW',.297885),('R_NORM',.299466)]:
        p=frozen if name=='Champion' else read(paths2[name]); m,_=evaluate(labels,p)
        check('T2_'+name+'_control',abs(m['ndcg']-want)<=1e-6 and m['rows']==618995 and m['search_groups']==18349 and m['evaluated_groups']==5958 and p.day.eq(2).all()); print('T2',name,m,flush=True)
        del p
    del labels,frozen; gc.collect()
    champion=CatBoostRanker().load_model(str(base/'T2_champion.cbm')); names=champion.feature_names_
    check('champion_feature_schema',len(names)==55 and len(set(names))==55 and not champion.get_cat_feature_indices()); del champion
    memory('feature construction',5.5)
    types={x:'float64' for x in names[:16]}|{'search_id':'str','item_id':'str','day':'int8','target':'int8','query':'str','title':'str'}
    parts=[]
    for part in pd.read_csv(ROOT/'data/train.csv',usecols=['search_id','item_id']+names[:16]+['query','title','target'],dtype=types,chunksize=100000): parts.append(part.loc[part.day.isin([0,1,2,3])].copy())
    raw=pd.concat(parts,ignore_index=True); del parts,part
    train=raw.loc[raw.day.isin([0,1,2])].sort_values('search_id',kind='stable'); valid=raw.loc[raw.day.eq(3)].sort_values('search_id',kind='stable'); del raw; gc.collect()
    check('split_days',train.day.isin([0,1,2]).all() and valid.day.eq(3).all()); validate_keys(train); validate_keys(valid); checks['unique_candidate_keys']=True
    check('disjoint_searches',not set(train.search_id).intersection(valid.search_id)); check_grouping(train); check_grouping(valid); checks['grouping_contiguous']=True
    checks['complete_searches_structural']='All selected-day rows retained, with search IDs disjoint across splits.'
    check('train_size',len(train)==1965827 and train.search_id.nunique()==57655); check('validation_size',len(valid)==628634 and valid.search_id.nunique()==18301)
    labels=valid[LABELS].copy(); frozen=read(base/'T3_oof.csv.gz'); m,_=evaluate(labels,frozen)
    check('T3_champion_control',abs(m['ndcg']-.290715)<=1e-6 and m['evaluated_groups']==5938); print('T3 Champion',m,flush=True); del frozen; gc.collect()
    y=train.target.to_numpy(dtype=np.float64); z,den=normalize(train.search_id.to_numpy(),y); poscount=pd.Series(y>0).groupby(train.search_id.to_numpy(),sort=False).transform('sum').to_numpy()
    check('target_domain',np.isin(y,[0,1,3]).all()); check('normalized_finite_range',np.isfinite(z).all() and (z>=0).all() and (z<=1+1e-12).all()); check('positive_and_zero_alignment',np.array_equal(y>0,z>0) and (z[y==0]==0).all()); check('single_positive_normalized_one',np.allclose(z[(poscount==1)&(y>0)],1,atol=1e-12,rtol=0))
    zz,zd=normalize(train.search_id.to_numpy(),z); check('positive_normalized_ideal_one',np.allclose(zd[den>0],1,atol=1e-12,rtol=0)); check('zero_searches_retained',(z[den==0]==0).all())
    perden=pd.DataFrame({'id':train.search_id.to_numpy(),'den':den}).drop_duplicates('id').den
    stats=dict(training_rows=len(y),training_searches=len(perden),all_zero_training_searches=int((perden==0).sum()),positive_training_searches=int((perden>0).sum()),positive_candidates=int((y>0).sum()),raw_mean=float(y.mean()),raw_std=float(y.std()),normalized_mean=float(z.mean()),normalized_std=float(z.std()),normalized_positive_mean=float(z[z>0].mean()),normalized_positive_quantiles={str(q):float(np.quantile(z[z>0],q)) for q in [0,.25,.5,.75,.9,.95,.99,1]},training_idcg_summary={str(q):float(perden.quantile(q)) for q in [0,.25,.5,.75,.9,.95,.99,1]}); dump('target_statistics.json',stats)
    del zz,zd,den,poscount,perden; gc.collect()
    fitted=fit_idf(train[['query','title']]); checks['idf_training_only_structural']='fit_idf called only with training days 0, 1, 2.'
    x=transform(train.drop(columns='target'),fitted,names); del train; gc.collect(); xv=transform(valid.drop(columns='target'),fitted,names); del valid,fitted; gc.collect()
    modelparams={'catboost_version':catboost.__version__,'requested':params,'models':{},'note':'Automatically derived target-dependent parameters may differ between folds.'}
    for name,response in [('R_RAW',y),('R_NORM',z)]:
        memory(name+' fitting',4.5); pool=Pool(x,label=response,thread_count=4); model=CatBoostRegressor(**params); t=time.monotonic(); print('Training',name,flush=True); model.fit(pool); elapsed=time.monotonic()-t
        check(name+'_model_schema',model.tree_count_==900 and model.feature_names_==names and not model.get_cat_feature_indices()); modelparams['models'][name]={'effective':model.get_all_params(),'training_seconds':elapsed,'tree_count':model.tree_count_}
        path=RUN/(name+'.cbm'); path.touch(exist_ok=False); model.save_model(str(path)); pred=labels.assign(score=model.predict(xv,thread_count=4)); align(labels,pred); pred.to_csv(RUN/(name+'_T3_oof.csv.gz'),index=False,mode='x',float_format='%.17g'); m,_=evaluate(labels,pred); check(name+'_evaluated_searches',m['evaluated_groups']==5938); del pred,pool,model; gc.collect(); print(name,elapsed,flush=True)
    dump('model_parameters.json',modelparams); del x,xv,y,z,labels; gc.collect()
    preds={k:pd.concat([read(paths2[k]),read(base/'T3_oof.csv.gz' if k=='Champion' else RUN/(k+'_T3_oof.csv.gz'))],ignore_index=True) for k in paths2}
    labels=preds['Champion'][LABELS]; check('T23_disjoint_searches',not set(labels.loc[labels.day.eq(2),'search_id']).intersection(labels.loc[labels.day.eq(3),'search_id']))
    metrics=[]; groups={}
    for k,p in preds.items():
        m,g=evaluate(labels,p); groups[k]=g; check(k+'_T23_counts',m['rows']==1247629 and m['search_groups']==36650 and m['evaluated_groups']==11896)
        if k=='Champion': check('T23_champion_control',abs(m['ndcg']-.295921)<=1e-6)
        for fold,day in [('T2',2),('T3',3),('T23',None)]:
            sub=g if day is None else g[g.day.eq(day)]; metrics.append(dict(fold=fold,model=k,ndcg=float(sub.ndcg.mean()),evaluated_searches=int(sub.ndcg.count())))
    pd.DataFrame(metrics).to_csv(RUN/'metrics.csv',index=False,mode='x')
    rows=[]
    for a,b in [('Champion','R_RAW'),('Champion','R_NORM'),('R_RAW','R_NORM')]:
        result,_=compare(labels,preds[a],preds[b],repetitions=10000,seed=42)
        for fold,r,n in [('T2',result['by_day']['2'],5958),('T3',result['by_day']['3'],5938),('T23',result,11896)]:
            check(f'{fold}_{b}_minus_{a}_counts',r['improved']+r['degraded']+r['unchanged']==n); rows.append(dict(fold=fold,comparison=b+' minus '+a,baseline_ndcg=r['baseline'],challenger_ndcg=r['challenger'],delta=r['delta'],ci_lower=r['ci95'][0],ci_upper=r['ci95'][1],improved=r['improved'],degraded=r['degraded'],unchanged=r['unchanged']))
    pd.DataFrame(rows).to_csv(RUN/'paired_comparisons.csv',index=False,mode='x')
    positives=labels.target.gt(0).groupby(labels.search_id).sum(); segments=[]
    for fold,day,expected in [('T2',2,(3172,2786)),('T3',3,(3199,2739)),('T23',None,(6371,5525))]:
        for i,(name,mask) in enumerate([('SINGLE_POSITIVE',positives==1),('MULTIPLE_POSITIVES',positives>=2)]):
            ids=positives.index[mask]; vals={k:g.loc[g.index.intersection(ids)] for k,g in groups.items()}; vals={k:(g if day is None else g[g.day.eq(day)]).ndcg.dropna() for k,g in vals.items()}; row={'fold':fold,'segment':name,'evaluated_searches':len(vals['Champion'])}; check(fold+'_'+name+'_count',len(vals['Champion'])==expected[i] and all(len(v)==expected[i] for v in vals.values()))
            for k,v in vals.items(): row[k+'_ndcg']=v.mean(); row[k+'_zero_rate']=v.eq(0).mean()
            row['R_NORM_minus_R_RAW']=row['R_NORM_ndcg']-row['R_RAW_ndcg']; row['R_NORM_minus_Champion']=row['R_NORM_ndcg']-row['Champion_ndcg']; segments.append(row)
    pd.DataFrame(segments).to_csv(RUN/'segment_metrics.csv',index=False,mode='x'); checks['status']='PASS'; return metrics,rows,segments,stats,modelparams
if __name__=='__main__':
    print('Run:',RUN,flush=True)
    try: result=main()
    except Exception as exc:
        checks['status']='BLOCKED' if isinstance(exc,Blocked) else 'FAIL'; checks['reason']=str(exc); traceback.print_exc(); result=None
    checks['runtime_seconds']=time.monotonic()-START; checks['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024; dump('validation_checks.json',checks)
    with (RUN/'REPORT.md').open('x') as f:
        f.write('# E02-B\n\nStatus: '+checks['status']+'\n\n')
        if result:
            for title,table in zip(['Metrics','Paired comparisons','Segments','Target statistics','Model parameters'],result): f.write('## '+title+'\n\n```json\n'+json.dumps(table,indent=2,default=str)+'\n```\n\n')
        f.write('## Validation and resources\n\n```json\n'+json.dumps(checks,indent=2)+'\n```\n')
    print(checks['status'],RUN,flush=True); sys.exit({'PASS':0,'FAIL':1,'BLOCKED':2}[checks['status']])
