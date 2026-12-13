import os
from pathlib import Path
R=Path.cwd()
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
for v in ('TMPDIR','TMP','TEMP'): os.environ[v]=str(R/'tmp')
import time, datetime, hashlib, json, resource, subprocess, sys, gc, traceback
start=time.monotonic(); utc=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
rt={'start_utc':utc(),'staging_duration_seconds':None}; ck={}; status='INVALID'; fits=0
import numpy as np, pandas as pd, catboost
from catboost import CatBoostRegressor,CatBoostRanker,Pool
from core.champion import fit_idf,transform
from core.folds import check_grouping
from pack_submission import align_predictions
K=['search_id','item_id']; typ=dict.fromkeys(K,'str')
params=dict(loss_function='RMSE',iterations=900,depth=7,learning_rate=.05,l2_leaf_reg=5.,random_seed=42,task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
def check(k,v):
 ck[k]=bool(v)
 if not v: raise ValueError('Failed check: '+k)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
 with open(p,'x') as f:json.dump(x,f,indent=2,default=str,allow_nan=False);f.write('\n')
def mem(phase,req):
 n=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))*1024
 for line in open('/proc/self/cgroup'):
  if line.startswith('0::'):
   p=Path('/sys/fs/cgroup')/line.strip()[3:].lstrip('/')
   for q in (p,*p.parents):
    a,b=q/'memory.max',q/'memory.current'
    if a.is_file() and b.is_file() and a.read_text().strip()!='max':n=min(n,max(0,int(a.read_text())-int(b.read_text())))
 rt.setdefault('memory_checks',[]).append(dict(phase=phase,available_bytes=n,required_bytes=req*2**30));print(phase,n/2**30,flush=True)
 if n<req*2**30:raise MemoryError(f'{phase}: available {n/2**30:.3f} GiB below required {req} GiB')
def readkeys(p):return pd.read_csv(p,usecols=K,dtype=typ,keep_default_na=False)
def rank(df):
 s=df.sort_values(['search_id','score','item_id'],ascending=[True,False,True],kind='stable');return s[s.groupby('search_id',sort=False).cumcount()<10].groupby('search_id',sort=False).item_id.agg(tuple)
def load(p,names,training):
 types={x:'float64' for x in names[:16]} | typ | {'day':'int8','query':'str','title':'str'}
 cols=K+names[:16]+['query','title']
 if training:types['target']='int8';cols+=['target']
 parts=list(pd.read_csv(p,usecols=cols,dtype=types,chunksize=100000));a=pd.concat(parts,ignore_index=True);del parts
 a=a.sort_values('search_id',kind='stable');check('train_keys' if training else 'test_keys',not a[K].isna().any().any() and not a[K].eq('').any().any() and not a.duplicated(K).any());check_grouping(a)
 check(('train' if training else 'test')+'_day_groups',a.groupby('search_id',sort=False).day.nunique().eq(1).all())
 return a
try:
 t=time.monotonic(); ch=CatBoostRanker().load_model('models/Champion_full.cbm'); names=ch.feature_names_; cp=ch.get_all_params(); meta=json.loads(ch.get_metadata()['params'])
 check('champion_model',ch.tree_count_==700 and len(names)==55 and len(set(names))==55 and not ch.get_cat_feature_indices() and cp['depth']==7 and np.isclose(cp['learning_rate'],.05) and np.isclose(cp['l2_leaf_reg'],1e-20,atol=1e-25) and cp['random_seed']==42 and meta['loss_function']=={'type':'YetiRank','params':{}})
 frozen=pd.read_csv('inputs/Champion_submission.csv',dtype=typ,keep_default_na=False,float_precision='round_trip'); keys=readkeys('inputs/test.csv.gz'); sample=pd.read_csv('inputs/sample_submission.csv',dtype=typ,keep_default_na=False,float_precision='round_trip')
 check('frozen_schema',list(frozen.columns)==K+['score']);check('test_size',len(keys)==979632 and keys.search_id.nunique()==29368)
 align_predictions(keys,frozen);align_predictions(keys,sample);ck['candidate_sets_match']=True
 pack=lambda a,b:subprocess.run([sys.executable,'-B','pack_submission.py',a,'--candidates','inputs/test.csv.gz','--output',b],check=True)
 pack('inputs/Champion_submission.csv','diagnostics/Champion_repacked.txt')
 a=Path('diagnostics/Champion_repacked.txt');b=Path('inputs/Champion_submission-top10.txt');ck['champion_control']={'repacked_sha256':sha(a),'original_sha256':sha(b),'repacked_bytes':a.stat().st_size,'original_bytes':b.stat().st_size};check('champion_repacked_identical',a.read_bytes()==b.read_bytes())
 rt['control_seconds']=time.monotonic()-t; del sample;gc.collect()
 mem('before full feature construction',7)
 t=time.monotonic();train=load('inputs/train.csv',names,True);rt['data_loading_seconds']=time.monotonic()-t
 check('train_dimensions',len(train)==3241272 and train.search_id.nunique()==95040);check('training_days',set(train.day.unique())==set(range(5)));check('targets',train.target.value_counts().to_dict()=={0:3178626,1:61078,3:1568})
 t=time.monotonic();y=train.target.to_numpy(dtype=np.float64);fitted=fit_idf(train[['query','title']]);x=transform(train.drop(columns='target'),fitted,names);check('train_schema',list(x.columns)==names);del train;gc.collect();rt['feature_construction_seconds']=time.monotonic()-t
 mem('before fit',4);pool=Pool(x,label=y,thread_count=4);model=CatBoostRegressor(**params);t=time.monotonic();fits+=1;model.fit(pool);rt['training_seconds']=time.monotonic()-t
 model.save_model('models/R_RAW_full.cbm');del model,pool,x,y;gc.collect();model=CatBoostRegressor().load_model('models/R_RAW_full.cbm');rp=model.get_all_params();check('regressor_model',model.tree_count_==900 and model.feature_names_==names and not model.get_cat_feature_indices() and rp['loss_function']=='RMSE' and rp['depth']==7 and rp['random_seed']==42 and np.isclose(rp['learning_rate'],.05) and np.isclose(rp['l2_leaf_reg'],5))
 dump('diagnostics/model_parameters.json',{'champion':cp,'r_raw_requested':params,'r_raw_effective':rp,'ordered_features':names})
 t=time.monotonic();test=load('inputs/test.csv.gz',names,False);check('test_dimensions',len(test)==979632 and test.search_id.nunique()==29368 and set(test.day.unique())=={8,9,10,11,12});rt['data_loading_seconds']+=time.monotonic()-t
 t=time.monotonic();xt=transform(test,fitted,names);check('test_schema',list(xt.columns)==names);rt['feature_construction_seconds']+=time.monotonic()-t
 t=time.monotonic();r=model.predict(xt,thread_count=4);re=ch.predict(xt,thread_count=4);check('predictions_finite',np.isfinite(r).all() and np.isfinite(re).all());pred=test[K].copy();pred['score']=r;pred.to_csv('predictions/R_RAW_test.csv.gz',index=False,float_format='%.17g');rep=test[K].copy();rep['score']=re;del xt,test,r,re;gc.collect();rt['inference_seconds']=time.monotonic()-t
 aligned=align_predictions(rep[K],frozen);diff=np.abs(aligned.score.to_numpy()-rep.score.to_numpy());par={'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),'over_1e-10':int((diff>1e-10).sum()),'changed_top10':int((rank(rep)!=rank(aligned)).sum())};ck['champion_parity']=par;check('champion_parity_valid',par['over_1e-10']==0 and par['changed_top10']==0);del rep,aligned,diff;gc.collect()
 t=time.monotonic();base=align_predictions(keys,frozen).rename(columns={'score':'champion_score'});base['r_raw_score']=align_predictions(keys,pred).score.to_numpy()
 for col,z in [('champion_score','champion_z'),('r_raw_score','r_raw_z')]:
  g=base.groupby('search_id',sort=False)[col];mean=g.transform('mean');std=g.transform('std',ddof=0);base[z]=(base[col]-mean)/std.clip(lower=1e-8);base.loc[std.eq(0),z]=0;ck[col+'_constant_searches']=int(base.loc[std.eq(0),'search_id'].nunique());check(z+'_finite',np.isfinite(base[z]).all())
 base['blend_score']=.8*base.champion_z+.2*base.r_raw_z;check('blend_finite',np.isfinite(base.blend_score).all());base.to_csv('predictions/B_RAW_components.csv.gz',index=False,float_format='%.17g')
 sample=pd.read_csv('inputs/sample_submission.csv',dtype=typ,keep_default_na=False,float_precision='round_trip');out=align_predictions(sample[K],base[K+['blend_score']].rename(columns={'blend_score':'score'}));out.to_csv('submission.csv',index=False,float_format='%.17g');saved=pd.read_csv('submission.csv',dtype=typ,keep_default_na=False,float_precision='round_trip');align_predictions(keys,saved);check('roundtrip',np.array_equal(saved.score.to_numpy(),out.score.to_numpy()));ck['final']={'rows':len(saved),'searches':int(saved.search_id.nunique()),'duplicate_keys':int(saved.duplicated(K).sum()),'missing_candidates':0,'nonfinite':int((~np.isfinite(saved.score)).sum())}
 r1=rank(frozen);r2=rank(saved);check('ranking_groups',r1.index.equals(r2.index));ordered=(r1!=r2);top1=sum(a[0]!=b[0] for a,b in zip(r1,r2));over=[len(set(a)&set(b))/len(a) for a,b in zip(r1,r2)];changes={'searches':len(r1),'identical_ordered_top10':int((~ordered).sum()),'changed_ordered_top10':int(ordered.sum()),'changed_membership':sum(set(a)!=set(b) for a,b in zip(r1,r2)),'changed_top1':top1,'mean_top10_overlap':float(np.mean(over)),'changed_ordered_percent':float(100*ordered.mean()),'changed_top1_percent':100*top1/len(r1),'constant_champion':ck['champion_score_constant_searches'],'constant_r_raw':ck['r_raw_score_constant_searches']};dump('diagnostics/ranking_changes.json',changes);rt['blending_seconds']=time.monotonic()-t
 t=time.monotonic();pack('submission.csv','submission-top10.txt');rt['packing_seconds']=time.monotonic()-t
 new=Path('submission-top10.txt');lines=new.read_text(encoding='ascii').splitlines();old=b.read_text(encoding='ascii').splitlines();check('txt_format',len(lines)==3 and lines[0]=='BOOTCAMP-TOP10-1' and bool(lines[2]));check('fingerprint_match',lines[1]==old[1]);check('txt_changed',new.read_bytes()!=b.read_bytes());ck['packing']={'exit_code':0,'bytes':new.stat().st_size,'sha256':sha(new),'fingerprint_match':True};status='PASS'
except Exception as e:
 status='BLOCKED' if isinstance(e,MemoryError) else 'INVALID';ck['reason']=f'{type(e).__name__}: {e}';traceback.print_exc()
finally:
 rt['end_utc']=utc();rt['total_seconds']=time.monotonic()-start;rt['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;ck['status']=status;ck['fit_calls']=fits
 dump('diagnostics/validation_checks.json',ck);dump('diagnostics/runtime.json',rt)
 manifest={'experiment':'S01','run_id':R.name,'technical_status':status,'formula':'0.80 * Z_Champion + 0.20 * Z_R_RAW','new_model_fit_calls':fits,'original_files_overwritten':False,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'catboost':catboost.__version__,'model_paths':['models/Champion_full.cbm','models/R_RAW_full.cbm'],'requested_parameters':params,'artifacts':[str(p.relative_to(R)) for p in R.rglob('*') if p.is_file()],'final_hashes':{str(p):sha(p) for p in [Path('submission.csv'),Path('submission-top10.txt')] if p.exists()}}
 dump('manifest.json',manifest)
 with open('REPORT.md','x') as f:f.write('# S01 Experimental B_RAW\n\nStatus: '+status+'\n\nFixed blend: 0.80 * Z_Champion + 0.20 * Z_R_RAW.\n\nValidation: `diagnostics/validation_checks.json`; runtime: `diagnostics/runtime.json`.\n\nNo upload performed. No leaderboard improvement is implied.\n'+ ('\nFailure: '+ck.get('reason','')+'\n' if status!='PASS' else '\nFinal TXT: '+str(R/'submission-top10.txt')+'\n'))
 print('STATUS',status,'FIT CALLS',fits,'REASON',ck.get('reason',''),flush=True)
 sys.exit(0 if status=='PASS' else 2)
