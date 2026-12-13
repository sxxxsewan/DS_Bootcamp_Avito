"""E04-B: controlled temporal seed averaging; one fit maximum."""
import os, sys, time
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
START=time.monotonic(); V4=Path(__file__).resolve().parents[1]; ROOT=V4.parent
RUN=V4/'runs'/'E04B'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]); RUN.mkdir(parents=True); (RUN/'tmp').mkdir()
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
for k in ('TMPDIR','TMP','TEMP'): os.environ[k]=str(RUN/'tmp')
sys.path.insert(0,str(V4)); sys.dont_write_bytecode=True
import json, gc, resource, traceback
import numpy as np, pandas as pd, catboost
from catboost import CatBoostRanker, Pool
from core.champion import fit_idf, transform
from core.evaluation import KEY,LABELS,validate_keys,align,evaluate,ranking
from core.bootstrap import compare
from core.folds import FOLDS,check_grouping
E00=V4/'runs/E00/20261213T140339Z-3fe235f7'; E04=V4/'runs/E04A/20261213T160923Z-98023db4'
REG={2:V4/'runs/E02A/20261213T145558Z-be08f3aa/R_RAW_T2_oof.csv.gz',3:V4/'runs/E02B/20261213T150636Z-8a488256/R_RAW_T3_oof.csv.gz'}
checks={}; norms=[]; fits=0; status='FAILED'; reason=''; timing={}; projection=[]
def log(s): print(datetime.now(timezone.utc).isoformat(),s,flush=True)
def dump(n,x):
 with (RUN/n).open('w') as f: json.dump(x,f,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)); f.write('\n')
def check(n,ok,actual=None):
 checks[n]={'pass':bool(ok),'actual':actual}
 if not ok: raise ValueError(n+': '+str(actual))
def memory(phase,threshold):
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 for line in Path('/proc/self/cgroup').read_text().splitlines():
  if line.startswith('0::'):
   p=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
   for q in (p,*p.parents):
    a,b=q/'memory.max',q/'memory.current'
    if a.is_file() and b.is_file() and a.read_text().strip()!='max': avail=min(avail,max(0,int(a.read_text())-int(b.read_text())))
 check('memory_'+phase,avail>=threshold*2**30,{'available_gib':avail/2**30,'required_gib':threshold})
def read(path,labels):
 p=pd.read_csv(path,dtype=dict.fromkeys(KEY,'str'),keep_default_na=False,float_precision='round_trip')
 check('schema_'+path.name,list(p.columns)==LABELS+['score'],list(p.columns)); return align(labels,p)
def norm(labels,s,fold,name):
 s=pd.Series(np.asarray(s,dtype=np.float64)); g=s.groupby(labels.search_id.reset_index(drop=True),sort=False); mean=g.transform('mean'); std=g.transform(lambda x:x.std(ddof=0)); z=(s-mean)/std.clip(lower=1e-8); z[std.eq(0)]=0
 t=pd.DataFrame({'id':labels.search_id.to_numpy(),'s':s,'z':z}).sort_values(['id','s'],kind='stable'); same=t.id.eq(t.id.shift()); dz=t.z.diff(); violations=int((same & dz.lt(0)).sum()); ties=int((same & t.s.eq(t.s.shift()) & dz.ne(0)).sum())
 record={'fold':fold,'component':name,'constant_searches':int(labels.loc[std.eq(0).to_numpy(),'search_id'].nunique()),'ordering_violations':violations,'unequal_ties':ties}; norms.append(record); pd.DataFrame(norms).to_csv(RUN/'normalization_checks.csv',index=False)
 check('normalization_'+fold+'_'+name,np.isfinite(s).all() and np.isfinite(z).all() and z[std.eq(0)].eq(0).all() and violations==ties==0,record); return z.to_numpy()
def ensembles(labels,p,fold):
 z={n:norm(labels,p[n].score,fold,n) for n in ('Y42','Y2026','R_RAW')}
 for n,s in {'Y_AVG2':.5*z['Y42']+.5*z['Y2026'],'B_RAW':.8*z['Y42']+.2*z['R_RAW'],'B_SEED2':.4*z['Y42']+.4*z['Y2026']+.2*z['R_RAW']}.items(): p[n]=labels.assign(score=s)
def dimensions(frame,rows,groups,days,name):
 validate_keys(frame); check_grouping(frame); a=[len(frame),int(frame.search_id.nunique()),sorted(map(int,frame.day.unique()))]; check(name+'_dimensions',a==[rows,groups,days],a); check(name+'_labels',frame.target.isin([0,1,3]).all() and frame.groupby('search_id').day.nunique().eq(1).all())
def main():
 global fits,status,projection
 cfg=json.loads((V4/'configs/champion.json').read_text())['training']; expected=dict(loss_function='YetiRank',iterations=700,depth=7,learning_rate=.05,random_seed=42,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False); check('config',cfg==expected,cfg)
 frozen=CatBoostRanker().load_model(str(ROOT/'models/catboost_ranker_temporal_fold_1.cbm')); names=frozen.feature_names_; fp=frozen.get_all_params(); check('frozen_schema',len(names)==len(set(names))==55 and not frozen.get_cat_feature_indices() and frozen.tree_count_==700 and fp['random_seed']==42,{'features':len(names),'trees':frozen.tree_count_}); check('fold',FOLDS['T3']==((0,1,2),(3,)))
 projection=KEY+names[:16]+['query','title','target']; types={x:'float64' for x in names[:16]}|dict.fromkeys(KEY,'str')|{'day':'int8','target':'int8','query':'str','title':'str'}
 log('Loading projected data and authoritative labels'); parts=[]
 for p in pd.read_csv(ROOT/'data/train.csv',usecols=projection,dtype=types,chunksize=100000): parts.append(p.loc[p.day.isin((0,1,2,3))])
 raw=pd.concat(parts,ignore_index=True); del parts
 train=raw.loc[raw.day.isin((0,1,2))].sort_values('search_id',kind='stable'); valid=raw.loc[raw.day.eq(3)].sort_values('search_id',kind='stable'); del raw; gc.collect()
 dimensions(train,1965827,57655,[0,1,2],'train'); dimensions(valid,628634,18301,[3],'T3'); check('temporal',not train.search_id.isin(valid.search_id).any() and train.day.max()<valid.day.min())
 labels2=train.loc[train.day.eq(2),LABELS].copy().reset_index(drop=True); labels3=valid[LABELS].copy().reset_index(drop=True); dimensions(labels2,618995,18349,[2],'T2')
 log('Verifying frozen T2 reconstruction'); p2={'Y42':read(E00/'T2_oof.csv.gz',labels2),'Y2026':read(E04/'T2_Y2026_oof.csv.gz',labels2),'R_RAW':read(REG[2],labels2)}; ensembles(labels2,p2,'T2')
 expected2={'Y42':.30110971,'Y2026':.29889361,'Y_AVG2':.30215359,'R_RAW':.29788492,'B_RAW':.30270174,'B_SEED2':.30453192}
 for n in expected2:
  m,_=evaluate(labels2,p2[n]); check('T2_metric_'+n,m['evaluated_groups']==5958 and abs(m['ndcg']-expected2[n])<=1e-7,m)
 for n in ('Y_AVG2','B_RAW','B_SEED2'):
  q=read(E04/('T2_'+n+'_oof.csv.gz'),labels2); d=np.abs(q.score.to_numpy()-p2[n].score.to_numpy()); a=ranking(q).groupby('search_id',sort=False).head(10)[KEY].reset_index(drop=True); b=ranking(p2[n]).groupby('search_id',sort=False).head(10)[KEY].reset_index(drop=True); check('T2_reconstruction_'+n,d.max()<=1e-10 and a.equals(b),{'max_abs':float(d.max()),'top10_equal':a.equals(b)})
 del p2,q,a,b,d; gc.collect()
 log('Verifying T3 controls and frozen feature parity'); y42=read(E00/'T3_oof.csv.gz',labels3); reg=read(REG[3],labels3)
 for n,p,ref in [('Y42',y42,.290715),('R_RAW',reg,.288316)]:
  m,_=evaluate(labels3,p); check('T3_control_'+n,m['evaluated_groups']==5938 and abs(m['ndcg']-ref)<=1e-6,m)
 zy=norm(labels3,y42.score,'T3','Y42'); zr=norm(labels3,reg.score,'T3','R_RAW'); br=labels3.assign(score=.8*zy+.2*zr); m,_=evaluate(labels3,br); check('T3_control_B_RAW',abs(m['ndcg']-.292522)<=1e-6,m); del zy,zr,br,m,reg; gc.collect()
 memory('before_feature_construction',5.0); fitted=fit_idf(train[['query','title']]); x=transform(valid.drop(columns='target'),fitted,names); check('validation_schema',list(x.columns)==names)
 reproduced=frozen.predict(x,thread_count=4); d=np.abs(reproduced-y42.score.to_numpy()); parity={'exact':int((d==0).sum()),'max_abs':float(d.max()),'mean_abs':float(d.mean()),'mismatches':int((d>1e-10).sum())}; check('T3_frozen_full_parity',len(d)==628634 and parity['mismatches']==0,parity); del x,reproduced,d,y42; gc.collect()
 x=transform(train.drop(columns='target'),fitted,names); pool=Pool(x,label=train.target,group_id=train.search_id,thread_count=4); check('pool_schema',pool.get_feature_names()==names); del x,train; gc.collect(); memory('before_training',4.0)
 log('Starting only permitted model fit'); model=CatBoostRanker(**dict(cfg,random_seed=2026)); fits=1; t=time.monotonic(); model.fit(pool); timing['training_seconds']=time.monotonic()-t; model.save_model(str(RUN/'T3_Y2026.cbm')); del model,pool; gc.collect(); model=CatBoostRanker().load_model(str(RUN/'T3_Y2026.cbm'))
 a,b=fp,model.get_all_params(); differences={k:{'Y42':a.get(k),'Y2026':b.get(k)} for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}; meta={n:json.loads(m.get_metadata()['params']) for n,m in [('Y42',frozen),('Y2026',model)]}; histories={n:json.loads(m.get_metadata()['training'])['metrics']['test_metrics_history'] for n,m in [('Y42',frozen),('Y2026',model)]}; dump('effective_parameters.json',{'Y42':a,'Y2026':b,'differences':differences,'thread_counts':{n:v['system_options']['thread_count'] for n,v in meta.items()},'test_histories':histories}); check('effective_parameters',set(differences)=={'random_seed'} and model.tree_count_==700 and model.feature_names_==names and not model.get_cat_feature_indices() and all(not h for h in histories.values()) and meta['Y2026']['system_options']['thread_count']==4,differences)
 log('Predicting T3 and writing OOF artifacts'); x=transform(valid.drop(columns='target'),fitted,names); scores=model.predict(x,thread_count=4); del x,valid,fitted,model,frozen; gc.collect()
 p3={'Y42':read(E00/'T3_oof.csv.gz',labels3),'Y2026':labels3.assign(score=scores),'R_RAW':read(REG[3],labels3)}; ensembles(labels3,p3,'T3')
 for n in ('Y2026','Y_AVG2','B_RAW','B_SEED2'):
  path=RUN/('T3_'+n+'_oof.csv.gz'); p3[n].to_csv(path,index=False,compression='gzip',float_format='%.17g'); q=read(path,labels3); check('roundtrip_'+n,np.array_equal(q.score.to_numpy(),p3[n].score.to_numpy()),int((q.score.to_numpy()!=p3[n].score.to_numpy()).sum()))
 del p3,q,scores; gc.collect()
 log('Evaluating T2, T3 and T23'); p2={'Y42':read(E00/'T2_oof.csv.gz',labels2),'Y2026':read(E04/'T2_Y2026_oof.csv.gz',labels2),'R_RAW':read(REG[2],labels2)}
 for n in ('Y_AVG2','B_RAW','B_SEED2'): p2[n]=read(E04/('T2_'+n+'_oof.csv.gz'),labels2)
 p3={'Y42':read(E00/'T3_oof.csv.gz',labels3),'R_RAW':read(REG[3],labels3)}
 for n in ('Y2026','Y_AVG2','B_RAW','B_SEED2'): p3[n]=read(RUN/('T3_'+n+'_oof.csv.gz'),labels3)
 check('disjoint',not labels2.search_id.isin(labels3.search_id).any()); labels=pd.concat([labels2,labels3],ignore_index=True); preds={n:pd.concat([p2[n],p3[n]],ignore_index=True) for n in p2}; rows=[]; groups={}
 for n in p2:
  for fold,l,p,count in [('T2',labels2,p2[n],5958),('T3',labels3,p3[n],5938),('T23',labels,preds[n],11896)]:
   m,g=evaluate(l,p); check('metric_count_'+fold+'_'+n,m['evaluated_groups']==count,m); rows.append({'fold':fold,'model':n,**m}); groups[(fold,n)]=g
  vals=[r['ndcg'] for r in rows if r['model']==n]; check('weighted_'+n,abs(vals[2]-(vals[0]*5958+vals[1]*5938)/11896)<1e-14)
  if n in {'Y42','R_RAW','B_RAW'}: check('T23_control_'+n,abs(vals[2]-{'Y42':.295921,'R_RAW':.293108,'B_RAW':.297621}[n])<=1e-6,vals[2])
 metrics=pd.DataFrame(rows); metrics.to_csv(RUN/'metrics.csv',index=False)
 summaries={}; comparisons=[]; primary=None
 for base,alt in [('B_RAW','B_SEED2'),('Y42','Y_AVG2'),('Y42','Y2026')]:
  summary,paired=compare(labels,preds[base],preds[alt],repetitions=10000,seed=42,batch=32); summaries[alt+'_minus_'+base]=summary
  if alt=='B_SEED2': primary=paired; paired.to_csv(RUN/'primary_paired_searches.csv.gz',compression='gzip')
  for fold,s,count in [('T2',summary['by_day']['2'],5958),('T3',summary['by_day']['3'],5938),('T23',summary,11896)]:
   check('paired_'+fold+'_'+alt,s['groups']==count and s['improved']+s['degraded']+s['unchanged']==count and abs(s['delta']-(s['challenger']-s['baseline']))<1e-14,s); comparisons.append({'fold':fold,'comparison':alt+' minus '+base,**{k:s[k] for k in ('groups','baseline','challenger','delta','improved','degraded','unchanged')},'ci_lower':s['ci95'][0],'ci_upper':s['ci95'][1]})
 dump('bootstrap_details.json',summaries); pd.DataFrame(comparisons).to_csv(RUN/'paired_comparisons.csv',index=False)
 seg=[]; comp=[]
 for fold,l,p,expected_counts in [('T2',labels2,p2,(3172,2786)),('T3',labels3,p3,(3199,2739)),('T23',labels,preds,(6371,5525))]:
  a=groups[(fold,'B_RAW')].dropna(subset=['ndcg']); b=groups[(fold,'B_SEED2')].dropna(subset=['ndcg']); check('paired_ids_'+fold,a.index.equals(b.index) and a.day.equals(b.day)); pos=l.assign(positive=l.target.gt(0)).groupby('search_id').positive.sum().reindex(a.index)
  for kind,mask,exp in [('SINGLE_POSITIVE',pos.eq(1),expected_counts[0]),('MULTIPLE_POSITIVE',pos.ge(2),expected_counts[1])]:
   count=int(mask.sum()); d=float((b.ndcg[mask]-a.ndcg[mask]).mean()); check('segment_'+fold+'_'+kind,count==exp,count); seg.append({'fold':fold,'segment':kind,'searches':count,'B_RAW':float(a.ndcg[mask].mean()),'B_SEED2':float(b.ndcg[mask].mean()),'delta':d,'weighted_contribution':d*count/len(a)})
  check('segment_reconstruction_'+fold,abs(sum(r['weighted_contribution'] for r in seg if r['fold']==fold)-float((b.ndcg-a.ndcg).mean()))<1e-14)
  tops=[]
  for n in ('B_RAW','B_SEED2'):
   rr=ranking(p[n]); rr=rr[rr.search_id.isin(a.index)]; tops.append(rr.groupby('search_id',sort=False).head(10).groupby('search_id',sort=False).item_id.agg(tuple).reindex(a.index))
  overlap=float(np.mean([len(set(x)&set(y))/len(x) for x,y in zip(*tops)])); top1=float(np.mean([x[0]!=y[0] for x,y in zip(*tops)]))*100; recovered=int((a.ndcg.eq(0)&b.ndcg.ne(0)).sum()); newly=int((a.ndcg.ne(0)&b.ndcg.eq(0)).sum()); net=recovered-newly; check('zero_'+fold,net==int(a.ndcg.eq(0).sum()-b.ndcg.eq(0).sum())); comp.append({'fold':fold,'mean_top10_set_overlap':overlap,'changed_top1_percent':top1,'recovered_zero':recovered,'newly_zero':newly,'net_zero_reduction':net})
 pd.DataFrame(seg).to_csv(RUN/'segment_metrics.csv',index=False); pd.DataFrame(comp).to_csv(RUN/'complementarity.csv',index=False)
 report='# E04-B temporal seed verification\n\nNo new Champion or public leaderboard inference.\n'
 for title,frame in [('Metrics',metrics),('Paired comparisons',pd.DataFrame(comparisons)),('Segments',pd.DataFrame(seg)),('Complementarity',pd.DataFrame(comp))]: report+='\n## '+title+'\n\n```\n'+frame.to_string(index=False)+'\n```\n'
 (RUN/'REPORT.md').write_text(report); status='PASS'
try: main()
except Exception as e: reason=str(e); traceback.print_exc()
finally:
 timing.update(total_seconds=time.monotonic()-START,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss); dump('validation_checks.json',checks); dump('runtime.json',timing)
 if status!='PASS': (RUN/'REPORT.md').write_text('# E04-B: FAILED\n\nReason: '+reason+'\n\nFits started: '+str(fits)+'\n')
 dump('manifest.json',{'technical_status':status,'reason':reason,'new_model_fits':fits,'run':str(RUN),'projection':projection,'inputs':[str(E00/'T2_oof.csv.gz'),str(E00/'T3_oof.csv.gz'),str(REG[2]),str(REG[3]),str(E04),str(ROOT/'models/catboost_ranker_temporal_fold_1.cbm'),str(ROOT/'data/train.csv')],'python':sys.version,'dependencies':{'numpy':np.__version__,'pandas':pd.__version__,'catboost':catboost.__version__}}); log(status+' '+reason+' '+str(RUN))
