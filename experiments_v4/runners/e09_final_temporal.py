import os,sys,time,datetime,uuid
from pathlib import Path
START=time.monotonic(); V4=Path(__file__).resolve().parents[1]; ROOT=V4.parent
RUN=V4/'runs/E09'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]); RUN.mkdir(parents=True,exist_ok=False)
for k in ('TMPDIR','TMP','TEMP'): os.environ[k]=str(RUN)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,str(V4))
import gc,json,re,unicodedata,resource,traceback
from functools import lru_cache
import numpy as np,pandas as pd
from catboost import CatBoostRegressor,Pool
from core.champion import TOKEN,fit_idf,transform
from core.evaluation import KEY,LABELS,align,evaluate,validate_keys
from core.bootstrap import compare
from core.folds import FOLDS,check_grouping
SPLIT=re.compile(r'[^\W\d_]+|\d+',re.UNICODE); HIDDEN=re.compile(r'\[скрыто\]',re.IGNORECASE)
NEW=['compact_query_containment','ordered_bigram_coverage','ordered_subsequence_match']
PARAMS=dict(loss_function='RMSE',iterations=900,depth=7,learning_rate=.05,l2_leaf_reg=5.,random_seed=42,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
paths={'Y42':V4/'runs/E00/20261213T140339Z-3fe235f7/T3_oof.csv.gz','R_RAW':V4/'runs/E02B/20261213T150636Z-8a488256/R_RAW_T3_oof.csv.gz','R_MATCH3':V4/'runs/E06B/20261213T172306Z-61c6e153/T3_R_MATCH3_oof.csv.gz','B_RAW':V4/'runs/E04B/20261213T162436Z-60561ae2/T3_B_RAW_oof.csv.gz','B_MATCH3':V4/'runs/E06B/20261213T172306Z-61c6e153/T3_B_MATCH3_oof.csv.gz','B_R35':V4/'runs/E08/20261213T181918Z-a2d6899e/T3_B_R35_oof.csv.gz'}
rawmodel=V4/'runs/E02B/20261213T150636Z-8a488256/R_RAW.cbm'; matchmodel=V4/'runs/E06B/20261213T172306Z-61c6e153/T3_R_MATCH3.cbm'; y4path=V4/'runs/E00/20261213T140339Z-3fe235f7/T4_oof.csv.gz'
checks={}; timing={}; effective={}; fits=[]; errors={}
def check(n,b,detail=None):
 checks[n]={'pass':bool(b),'detail':detail}
 if not b: raise ValueError(f'{n}: {detail}')
def dump(n,x):
 with (RUN/n).open('x') as f: json.dump(x,f,indent=2,default=str,allow_nan=False); f.write('\n')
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
 text=HIDDEN.sub(' ',unicodedata.normalize('NFKC',text).casefold().replace('ё','е')); ordinary=TOKEN.findall(text); return SPLIT.findall(' '.join(ordinary)),''.join(ordinary)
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
def read(path,labels=None):
 p=pd.read_csv(path,dtype=dict.fromkeys(KEY,'str'),keep_default_na=False,float_precision='round_trip'); check('schema_'+str(len(checks)),list(p.columns)==LABELS+['score']); return align(labels,p) if labels is not None else p
def save(name,p,labels):
 p.to_csv(RUN/name,index=False,mode='x',float_format='%.17g'); q=read(RUN/name,labels); check('roundtrip_'+name,np.array_equal(p.score.to_numpy(),q.score.to_numpy())); return q
def norm(labels,s):
 s=pd.Series(np.asarray(s,dtype=np.float64)); g=s.groupby(labels.search_id.reset_index(drop=True),sort=False); mean=g.transform('mean'); std=g.transform(lambda x:x.std(ddof=0)); z=(s-mean)/std.clip(lower=1e-8); z[std.eq(0)]=0
 check('normalization_'+str(len(checks)),np.isfinite(z).all()); return z.to_numpy()
def main():
 for i,(q,t,e) in enumerate([('RTX 3060','RTX3060',(1,1,1)),('red blue','red very blue',(0,0,1)),('red blue','blue red',(0,0,0)),('red red','red',(0,0,0)),('','anything',(0,0,0)),('red','red',(0,0,0))]): check('synthetic_'+str(i),features(q,t)==e)
 p3={}; first=read(paths['Y42']); l3=first[LABELS].copy(); p3['Y42']=align(l3,first); del first
 for n in list(paths)[1:]: p3[n]=read(paths[n],l3)
 ref={'Y42':.29071460,'R_RAW':.28831565,'R_MATCH3':.289546,'B_RAW':.29252218,'B_MATCH3':.293315,'B_R35':.29213509}
 for n in paths:
  m,_=evaluate(l3,p3[n]); check('T3_reference_'+n,(m['rows'],m['search_groups'],m['evaluated_groups'])==(628634,18301,5938) and abs(m['ndcg']-ref[n])< (1e-6 if n in ('R_MATCH3','B_MATCH3') else 1e-7),m)
 zy=norm(l3,p3['Y42'].score); zr=norm(l3,p3['R_RAW'].score); zm=norm(l3,p3['R_MATCH3'].score)
 for n,s in [('B_RAW',.8*zy+.2*zr),('B_MATCH3',.8*zy+.2*zm),('B_R35',.65*zy+.35*zr)]:
  errors[n]=float(np.max(np.abs(s-p3[n].score.to_numpy()))); check('T3_parity_'+n,errors[n]<=1e-10,errors[n])
 del zy,zr,zm,s; gc.collect(); print('T3 reconstruction verified',errors,flush=True)
 oldraw=CatBoostRegressor().load_model(str(rawmodel)); oldmatch=CatBoostRegressor().load_model(str(matchmodel)); names=oldraw.feature_names_
 check('frozen_schemas',len(names)==55 and len(set(names))==55 and oldmatch.feature_names_==names+NEW and not oldraw.get_cat_feature_indices() and not oldmatch.get_cat_feature_indices())
 memory('feature_construction',5)
 projection=KEY+names[:16]+['query','title','target']; types={x:'float64' for x in names[:16]}|dict.fromkeys(KEY,'str')|{'day':'int8','target':'int8','query':'str','title':'str'}
 parts=[]
 for part in pd.read_csv(ROOT/'data/train.csv',usecols=projection,dtype=types,chunksize=100000): parts.append(part)
 raw=pd.concat(parts,ignore_index=True); del parts,part
 check('total_dimensions',len(raw)==3241272 and raw.search_id.nunique()==95040)
 train=raw.loc[raw.day.isin(FOLDS['T4'][0])].sort_values('search_id',kind='stable'); valid=raw.loc[raw.day.isin(FOLDS['T4'][1])].sort_values('search_id',kind='stable'); del raw; gc.collect()
 for n,f,rows,groups,days in [('train',train,2594461,75956,FOLDS['T4'][0]),('valid',valid,646811,19084,FOLDS['T4'][1])]:
  validate_keys(f); check_grouping(f); check(n+'_dimensions',len(f)==rows and f.search_id.nunique()==groups and set(f.day.unique())==set(days)); check(n+'_labels',f.target.isin([0,1,3]).all() and f.groupby('search_id').day.nunique().eq(1).all())
 check('disjoint',not train.search_id.isin(valid.search_id).any()); labels=valid[LABELS].copy().reset_index(drop=True); y4=read(y4path,labels); m,_=evaluate(labels,y4); check('T4_Y42_reference',abs(m['ndcg']-.299937)<1e-6 and m['evaluated_groups']==labels.loc[labels.target.gt(0),'search_id'].nunique(),m)
 check('T3_T4_disjoint',not l3.search_id.isin(labels.search_id).any()); print('T4 data and Y42 verified',m,flush=True)
 print('Fit IDF and transform',flush=True); fitted=fit_idf(train[['query','title']]); xv=transform(valid.drop(columns='target'),fitted,names); x=transform(train.drop(columns='target'),fitted,names); del fitted; gc.collect()
 p4={'Y42':y4}
 for name,old in [('R_RAW',oldraw),('R_MATCH3',oldmatch)]:
  if name=='R_MATCH3':
   print('Construct matching features',flush=True); x=add_features(train,x); xv=add_features(valid,xv); query_info.cache_clear(); gc.collect()
  expected=names+(NEW if name=='R_MATCH3' else []); check(name+'_feature_schema',list(x.columns)==expected and list(xv.columns)==expected)
  memory(name+'_fit',4); pool=Pool(x,label=train.target.to_numpy(dtype=np.float64),thread_count=4); model=CatBoostRegressor(**PARAMS); print('Training',name,flush=True); start=time.monotonic(); fits.append(name); model.fit(pool); timing[name]=time.monotonic()-start
  path=RUN/('T4_'+name+'.cbm'); model.save_model(str(path)); print('Saved',name,'seconds',timing[name],flush=True); del model,pool; gc.collect()
  model=CatBoostRegressor().load_model(str(path)); check(name+'_model_schema',model.feature_names_==expected and not model.get_cat_feature_indices() and model.tree_count_==900 and model.random_seed_==42)
  a=old.get_all_params(); b=model.get_all_params(); diff={k:{'frozen':a.get(k),'new':b.get(k)} for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}; effective[name]={'frozen':a,'new':b,'differences':diff,'difference_note':'Defaults may depend on training data; inspect differences.'}; check(name+'_objective',b.get('loss_function')=='RMSE'); print(name,'effective parameter differences',diff,flush=True)
  p4[name]=save('T4_'+name+'_oof.csv.gz',labels.assign(score=model.predict(xv,thread_count=4)),labels); del model; gc.collect()
 del x,xv,train,valid; gc.collect()
 zy=norm(labels,p4['Y42'].score); zr=norm(labels,p4['R_RAW'].score); zm=norm(labels,p4['R_MATCH3'].score)
 for n,s in [('B_RAW',.8*zy+.2*zr),('B_MATCH3',.8*zy+.2*zm),('B_R35',.65*zy+.35*zr)]: p4[n]=save('T4_'+n+'_oof.csv.gz',labels.assign(score=s),labels)
 del zy,zr,zm,s; print('T4 predictions saved',flush=True)
 frames={'T3':(l3,p3),'T4':(labels,p4)}; l34=pd.concat([l3,labels],ignore_index=True); p34={n:pd.concat([p3[n],p4[n]],ignore_index=True) for n in paths}; frames['T34']=(l34,p34)
 metrics=[]; groups={}
 for fold,(lab,p) in frames.items():
  for n in paths:
   m,g=evaluate(lab,p[n]); metrics.append({'fold':fold,'model':n,**m}); groups[fold,n]=g
  print('Evaluated',fold,flush=True)
 met=pd.DataFrame(metrics); met.to_csv(RUN/'metrics.csv',index=False,mode='x',float_format='%.17g')
 comps=[]; segments=[]; boots={}
 for n in ('B_MATCH3','B_R35'):
  summary,paired=compare(l34,p34['B_RAW'],p34[n],repetitions=20000,seed=42,batch=32); boots[n]=summary
  for fold,v in [('T3',summary['by_day']['3']),('T4',summary['by_day']['4']),('T34',summary)]:
   comps.append({'fold':fold,'comparison':n+' minus B_RAW',**{k:v[k] for k in ('groups','baseline','challenger','delta','improved','degraded','unchanged')},'ci_lower':v['ci95'][0],'ci_upper':v['ci95'][1]})
   lab=frames[fold][0]; a=groups[fold,'B_RAW'].dropna(subset=['ndcg']); b=groups[fold,n].dropna(subset=['ndcg']); check(n+'_'+fold+'_paired',a.index.equals(b.index)); pos=lab.target.gt(0).groupby(lab.search_id).sum().reindex(a.index); contact=lab.target.eq(3).groupby(lab.search_id).any().reindex(a.index); delta=b.ndcg-a.ndcg; rec=int((a.ndcg.eq(0)&b.ndcg.gt(0)).sum()); new=int((a.ndcg.gt(0)&b.ndcg.eq(0)).sum())
   for seg,mask in [('one_positive',pos.eq(1)),('multiple_positive',pos.ge(2)),('target_3',contact)]: segments.append({'fold':fold,'comparison':n+' minus B_RAW','segment':seg,'searches':int(mask.sum()),'mean_delta':float(delta[mask].mean()) if mask.any() else None,'recovered_zero':rec,'newly_zero':new,'net_zero_reduction':rec-new})
  print('Bootstrap complete',n,flush=True)
 dump('bootstrap_details.json',boots); dump('effective_parameters.json',effective)
 comp=pd.DataFrame(comps); seg=pd.DataFrame(segments); comp.to_csv(RUN/'paired_comparisons.csv',index=False,mode='x',float_format='%.17g'); seg.to_csv(RUN/'segment_metrics.csv',index=False,mode='x',float_format='%.17g')
 report='# E09 final temporal validation\n\nT4 is a historical temporal holdout, not perfectly independent unseen data. No automatic promotion.\n\nT3 reconstruction errors: '+str(errors)+'\n'
 for title,table in [('NDCG@10',met),('Paired bootstrap',comp),('Segments and zero transitions',seg)]: report+='\n## '+title+'\n\n```\n'+table.to_string(index=False,float_format=lambda x:f'{x:.8f}')+'\n```\n'
 (RUN/'REPORT.md').write_text(report)
status='FAIL'; reason=None
print('RUN',RUN,flush=True)
try: main(); status='PASS'
except Exception as e: reason=repr(e); traceback.print_exc()
finally:
 runtime={'training_seconds':timing,'total_seconds':time.monotonic()-START,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}; dump('validation_checks.json',checks); dump('runtime.json',runtime); dump('manifest.json',{'status':status,'reason':reason,'run':str(RUN),'fits':fits,'T3_parity':errors,'runtime':runtime,'historical_holdout':True}); print(status,reason,runtime,flush=True)
sys.exit(0 if status=='PASS' else 1)
