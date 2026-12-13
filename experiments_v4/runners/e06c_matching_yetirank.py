"""E06-C: fixed structured matching regression on T2 and T3."""
import os, sys, time, uuid, datetime
from pathlib import Path
START=time.monotonic()
V4=Path(__file__).resolve().parents[1]; ROOT=V4.parent
RUN=V4/'runs'/'E06C'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
RUN.mkdir(parents=True,exist_ok=False)
for k in ('TMPDIR','TMP','TEMP'): os.environ[k]=str(RUN)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,str(V4))
import gc, json, re, unicodedata, resource, traceback
from functools import lru_cache
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRanker, Pool
from core.champion import TOKEN, fit_idf, transform
from core.evaluation import KEY,LABELS,align,evaluate,validate_keys
from core.bootstrap import compare
from core.folds import FOLDS,check_grouping
SPLIT=re.compile(r'[^\W\d_]+|\d+',re.UNICODE); HIDDEN=re.compile(r'\[скрыто\]',re.IGNORECASE)
NEW=['compact_query_containment','ordered_bigram_coverage','ordered_subsequence_match']
PARAMS=dict(loss_function='YetiRank',iterations=700,depth=7,learning_rate=.05,random_seed=42,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
E00=V4/'runs/E00/20261213T140339Z-3fe235f7'
REG={2:V4/'runs/E02A/20261213T145558Z-be08f3aa',3:V4/'runs/E02B/20261213T150636Z-8a488256'}
BLEND={2:V4/'runs/E04A/20261213T160923Z-98023db4/T2_B_RAW_oof.csv.gz',3:V4/'runs/E04B/20261213T162436Z-60561ae2/T3_B_RAW_oof.csv.gz'}
EXPECT={2:(1346832,39306,618995,18349,5958),3:(1965827,57655,628634,18301,5938)}
REF={'Y42':[.30110971,.29071460,.29592089],'R_RAW':[.29788492,.28831565,.29310833],'B_RAW':[.30270174,.29252218,.29762052]}
checks={}; timing={}; effective={}; fits=[]; status='FAIL'; reason=''; projection=[]
def check(n,b,detail=None):
    checks[n]={'pass':bool(b),'detail':detail}
    if not b: raise ValueError('Check failed: '+n+' '+str(detail))
def dump(name,obj):
    with (RUN/name).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False,default=str); f.write('\n')
def memory(phase,required):
    avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
            for p in (leaf,*leaf.parents):
                lim,cur=p/'memory.max',p/'memory.current'
                if lim.is_file() and cur.is_file() and lim.read_text().strip()!='max': avail=min(avail,max(0,int(lim.read_text())-int(cur.read_text())))
    gib=avail/2**30; print(phase,'available GiB',round(gib,2),flush=True); check('memory_'+phase,gib>=required,{'available_gib':gib,'required_gib':required})
def parse(text):
    text=HIDDEN.sub(' ',unicodedata.normalize('NFKC',text).casefold().replace('ё','е'))
    ordinary=TOKEN.findall(text); return SPLIT.findall(' '.join(ordinary)),''.join(ordinary)
@lru_cache(maxsize=100000)
def query_info(q): return parse(q)
def features(q,t):
    qs,qc=query_info(q); ts,tc=parse(t); qb,tb=set(zip(qs,qs[1:])),set(zip(ts,ts[1:])); it=iter(ts)
    return (int(len(qc)>=4 and qc in tc),len(qb&tb)/len(qb) if qb else 0,int(all(any(x==y for y in it) for x in qs)) if len(qs)>=2 else 0)
def add_features(raw,x):
    a=np.empty((len(raw),3),dtype=np.float32)
    for i,(q,t) in enumerate(zip(raw['query'].fillna(''),raw['title'].fillna(''))): a[i]=features(str(q),str(t))
    check('features_range_'+str(len(checks)),np.isfinite(a).all() and (a>=0).all() and (a<=1).all())
    for j,n in enumerate(NEW): x[n]=a[:,j]
    return x
def read(path,labels):
    p=pd.read_csv(path,dtype=dict.fromkeys(KEY,'str'),keep_default_na=False,float_precision='round_trip')
    check('schema_'+path.name,list(p.columns)==LABELS+['score']); return align(labels,p)
def save(name,p,labels):
    p.to_csv(RUN/name,index=False,mode='x',float_format='%.17g')
    q=read(RUN/name,labels); check('roundtrip_'+name,np.array_equal(p.score.to_numpy(),q.score.to_numpy())); return q
def norm(labels,s):
    s=pd.Series(np.asarray(s,dtype=np.float64)); g=s.groupby(labels.search_id.reset_index(drop=True),sort=False); mean=g.transform('mean'); std=g.transform(lambda x:x.std(ddof=0)); z=(s-mean)/std.clip(lower=1e-8); z[std.eq(0)]=0
    check('normalization_'+str(len(checks)),np.isfinite(z).all()); return z.to_numpy()
def main():
    global projection
    examples=[('RTX 3060','RTX3060',(1,1,1)),('red blue','red very blue',(0,0,1)),('red blue','blue red',(0,0,0)),('red red','red',(0,0,0)),('','anything',(0,0,0)),('red','red',(0,0,0))]
    for i,(q,t,expected) in enumerate(examples): check('synthetic_'+str(i),features(q,t)==expected,features(q,t))
    models={2:CatBoostRanker().load_model(str(E00/'T2_champion.cbm')),3:CatBoostRanker().load_model(str(ROOT/'models/catboost_ranker_temporal_fold_1.cbm'))}
    names=models[2].feature_names_; check('frozen_schema',len(names)==55 and len(set(names))==55 and all(m.feature_names_==names and not m.get_cat_feature_indices() and m.tree_count_==700 and m.get_all_params()['random_seed']==42 for m in models.values()))
    projection=KEY+names[:16]+['query','title','target']; types={x:'float64' for x in names[:16]}|dict.fromkeys(KEY,'str')|{'day':'int8','target':'int8','query':'str','title':'str'}
    all_labels={}; all_preds={}; importance=[]
    for d in (2,3):
        fold='T'+str(d); print('Starting',fold,flush=True); memory(fold+'_feature_construction',5)
        parts=[]
        for part in pd.read_csv(ROOT/'data/train.csv',usecols=projection,dtype=types,chunksize=100000): parts.append(part.loc[part.day.isin(list(range(d+1)))].copy())
        raw=pd.concat(parts,ignore_index=True); del parts,part
        train=raw.loc[raw.day.isin(FOLDS[fold][0])].sort_values('search_id',kind='stable'); valid=raw.loc[raw.day.isin(FOLDS[fold][1])].sort_values('search_id',kind='stable'); del raw; gc.collect()
        trn,trs,vn,vs,ev=EXPECT[d]
        for name,frame,rows,groups,days in [('train',train,trn,trs,FOLDS[fold][0]),('valid',valid,vn,vs,FOLDS[fold][1])]:
            validate_keys(frame); check_grouping(frame); check(fold+'_'+name+'_dimensions',len(frame)==rows and frame.search_id.nunique()==groups and set(frame.day.unique())==set(days)); check(fold+'_'+name+'_labels',frame.target.isin([0,1,3]).all() and frame.groupby('search_id').day.nunique().eq(1).all())
        check(fold+'_disjoint',not train.search_id.isin(valid.search_id).any()); labels=valid[LABELS].copy().reset_index(drop=True)
        p={'Y42':read(E00/(fold+'_oof.csv.gz'),labels),'R_RAW':read(REG[d]/('R_RAW_'+fold+'_oof.csv.gz'),labels),'B_RAW':read(BLEND[d],labels)}
        for n in p:
            m,g=evaluate(labels,p[n]); check(fold+'_reference_'+n,m['evaluated_groups']==ev and abs(m['ndcg']-REF[n][d-2])<1e-7,m)
        blend=.8*norm(labels,p['Y42'].score)+.2*norm(labels,p['R_RAW'].score); err=float(np.max(np.abs(blend-p['B_RAW'].score.to_numpy()))); check(fold+'_blend_parity',err<=1e-10,err)
        print(fold,'fit idf and validation transform',flush=True); fitted=fit_idf(train[['query','title']]); xv=transform(valid.drop(columns='target'),fitted,names)
        pred=models[d].predict(xv,thread_count=4); err=float(np.max(np.abs(pred-p['Y42'].score.to_numpy()))); check(fold+'_Y42_parity',err<=1e-10,err)
        xv=add_features(valid,xv); del valid; gc.collect()
        print(fold,'train transform',flush=True); x=transform(train.drop(columns='target'),fitted,names); x=add_features(train,x); y=train.target.to_numpy(dtype=np.float64); group=train.search_id.to_numpy(); del train,fitted; query_info.cache_clear(); gc.collect()
        check(fold+'_final_schema',list(x.columns)==names+NEW and list(xv.columns)==names+NEW)
        memory(fold+'_fit',4); pool=Pool(x,label=y,group_id=group,thread_count=4); del x,y,group; gc.collect()
        model=CatBoostRanker(**PARAMS); fits.append(fold); start=time.monotonic(); print('Training',fold,flush=True); model.fit(pool); timing[fold+'_training_seconds']=time.monotonic()-start
        path=RUN/(fold+'_Y_MATCH3.cbm'); check(fold+'_model_path',not path.exists()); model.save_model(str(path)); del model,pool; gc.collect()
        model=CatBoostRanker().load_model(str(path)); check(fold+'_model_schema',model.tree_count_==700 and model.feature_names_==names+NEW and not model.get_cat_feature_indices())
        old=models[d].get_all_params(); new=model.get_all_params(); dif={k:{'Y42':old.get(k),'Y_MATCH3':new.get(k)} for k in sorted(set(old)|set(new)) if old.get(k)!=new.get(k)}
        effective[fold]={'frozen':old,'new':new,'differences':dif}; check(fold+'_parameters',not dif,dif)
        imp=model.get_feature_importance(type='PredictionValuesChange',thread_count=4)
        importance.extend({'fold':fold,'feature':n,'importance':float(imp[names.index(n) if n in names else len(names)+NEW.index(n)])} for n in NEW)
        p['Y_MATCH3']=save(fold+'_Y_MATCH3_oof.csv.gz',labels.assign(score=model.predict(xv,thread_count=4)),labels)
        p['B_YMATCH3']=save(fold+'_B_YMATCH3_oof.csv.gz',labels.assign(score=.8*norm(labels,p['Y_MATCH3'].score)+.2*norm(labels,p['R_RAW'].score)),labels)
        all_labels[fold]=labels; all_preds[fold]=p
        del xv,model,imp; gc.collect(); print('Completed',fold,flush=True)
    dump('effective_parameters.json',effective); pd.DataFrame(importance).to_csv(RUN/'feature_importance.csv',index=False,mode='x')
    check('T23_disjoint',not all_labels['T2'].search_id.isin(all_labels['T3'].search_id).any())
    all_labels['T23']=pd.concat([all_labels['T2'],all_labels['T3']],ignore_index=True)
    all_preds['T23']={n:pd.concat([all_preds['T2'][n],all_preds['T3'][n]],ignore_index=True) for n in all_preds['T2']}
    rows=[]; groups={}
    for fold in ('T2','T3','T23'):
        labels=all_labels[fold]; expected={'T2':5958,'T3':5938,'T23':11896}[fold]; ids=None
        for n in ('Y42','R_RAW','Y_MATCH3','B_RAW','B_YMATCH3'):
            m,g=evaluate(labels,all_preds[fold][n]); check(fold+'_'+n+'_evaluated',m['evaluated_groups']==expected,m); current=g.dropna(subset=['ndcg']).index
            if ids is None: ids=current
            else: check(fold+'_'+n+'_evaluated_ids',ids.equals(current))
            if n in REF: check(fold+'_'+n+'_reference_final',abs(m['ndcg']-REF[n][('T2','T3','T23').index(fold)])<1e-7,m)
            rows.append({'fold':fold,'model':n,**m}); groups[fold,n]=g
    metrics=pd.DataFrame(rows); metrics.to_csv(RUN/'metrics.csv',index=False,mode='x')
    comparisons=[]; summaries={}
    for base,alt in [('B_RAW','B_YMATCH3'),('Y42','Y_MATCH3')]:
        s,_=compare(all_labels['T23'],all_preds['T23'][base],all_preds['T23'][alt],repetitions=10000,seed=42,batch=32); summaries[alt+'_minus_'+base]=s
        for fold,v in [('T2',s['by_day']['2']),('T3',s['by_day']['3']),('T23',s)]: comparisons.append({'fold':fold,'comparison':alt+' minus '+base,**{k:v[k] for k in ('groups','baseline','challenger','delta','improved','degraded','unchanged')},'ci_lower':v['ci95'][0],'ci_upper':v['ci95'][1]})
    dump('bootstrap_details.json',summaries); comp=pd.DataFrame(comparisons); comp.to_csv(RUN/'paired_comparisons.csv',index=False,mode='x')
    segments=[]
    for fold in ('T2','T3','T23'):
        a=groups[fold,'B_RAW'].dropna(subset=['ndcg']); b=groups[fold,'B_YMATCH3'].dropna(subset=['ndcg']); check(fold+'_segment_ids',a.index.equals(b.index)); labels=all_labels[fold]; pos=labels.target.gt(0).groupby(labels.search_id).sum().reindex(a.index)
        recovered=int((a.ndcg.eq(0)&b.ndcg.ne(0)).sum()); newly=int((a.ndcg.ne(0)&b.ndcg.eq(0)).sum())
        for name,mask in [('one_positive',pos.eq(1)),('multiple_positive',pos.ge(2))]: segments.append({'fold':fold,'segment':name,'searches':int(mask.sum()),'B_RAW':float(a.ndcg[mask].mean()),'B_YMATCH3':float(b.ndcg[mask].mean()),'delta':float((b.ndcg[mask]-a.ndcg[mask]).mean()),'recovered_zero':recovered,'newly_zero':newly,'net_zero_reduction':recovered-newly})
    seg=pd.DataFrame(segments); seg.to_csv(RUN/'segment_metrics.csv',index=False,mode='x')
    report='# E06-C controlled structured matching YetiRank\n'
    for title,frame in [('Metrics',metrics),('Paired comparisons',comp),('Segments and zero counts (fold totals repeated)',seg),('Feature importance',pd.DataFrame(importance))]: report+='\n## '+title+'\n\n```\n'+frame.to_string(index=False)+'\n```\n'
    (RUN/'REPORT.md').write_text(report)
print('RUN',RUN,flush=True)
try:
    main(); status='PASS'
except Exception as e:
    reason=str(e); traceback.print_exc()
finally:
    timing['total_seconds']=time.monotonic()-START; timing['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for name,obj in [('validation_checks.json',checks),('runtime.json',timing),('manifest.json',{'technical_status':status,'reason':reason,'fits_started':fits,'run':str(RUN),'projection':projection,'python':sys.version,'dependencies':{'numpy':np.__version__,'pandas':pd.__version__,'catboost':catboost.__version__}})]: dump(name,obj)
    if not (RUN/'effective_parameters.json').exists(): dump('effective_parameters.json',effective)
    if not (RUN/'REPORT.md').exists(): (RUN/'REPORT.md').write_text('# E06-C '+status+'\n\n'+reason+'\n')
    print(status,reason,RUN,flush=True)
sys.exit(0 if status=='PASS' else 1)
