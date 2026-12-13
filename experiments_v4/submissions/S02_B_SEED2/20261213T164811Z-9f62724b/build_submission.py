import os
from pathlib import Path
R=Path.cwd()
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
for v in ('TMPDIR','TMP','TEMP'): os.environ[v]=str(R/'tmp')
import time, datetime, hashlib, json, resource, subprocess, sys, gc, traceback
start=time.monotonic(); utc=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
rt={'start_utc':utc()}; ck={}; status='INVALID'; fits=0
import numpy as np, pandas as pd, catboost
from catboost import CatBoostRanker,Pool
from core.champion import fit_idf,transform
from core.folds import check_grouping
from pack_submission import align_predictions
K=['search_id','item_id']; typ=dict.fromkeys(K,'str')
params=json.loads(Path('reference/champion.json').read_text())['training']; assert params['random_seed']==42; params['random_seed']=2026
def check(k,v):
 ck[k]=bool(v)
 if not v: raise ValueError('Failed check: '+k)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
 with open(p,'w') as f:json.dump(x,f,indent=2,default=str,allow_nan=False);f.write('\n')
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
def read(p):return pd.read_csv(p,dtype=typ,keep_default_na=False,float_precision='round_trip')
def rank(df):
 s=df.sort_values(['search_id','score','item_id'],ascending=[True,False,True],kind='stable');return s[s.groupby('search_id',sort=False).cumcount()<10].groupby('search_id',sort=False).item_id.agg(tuple)
def load(p,names,training):
 types={x:'float64' for x in names[:16]} | typ | {'day':'int8','query':'str','title':'str'};cols=K+names[:16]+['query','title']
 if training:types['target']='int8';cols+=['target']
 parts=list(pd.read_csv(p,usecols=cols,dtype=types,chunksize=100000));a=pd.concat(parts,ignore_index=True);del parts
 a=a.sort_values('search_id',kind='stable');check('train_keys' if training else 'test_keys',not a[K].isna().any().any() and not a[K].eq('').any().any() and not a.duplicated(K).any());check_grouping(a)
 check(('train' if training else 'test')+'_day_groups',a.groupby('search_id',sort=False).day.nunique().eq(1).all());return a
def norm(base,col,z):
 g=base.groupby('search_id',sort=False)[col];mean=g.transform('mean');std=g.transform('std',ddof=0);base[z]=(base[col]-mean)/std.clip(lower=1e-8);base.loc[std.eq(0),z]=0;check(z+'_finite',np.isfinite(base[z]).all())
def pack(a,b):
 p=subprocess.run([sys.executable,'-B','pack_submission.py',a,'--candidates','inputs/test.csv.gz','--output',b]);check('packer_'+Path(b).stem,p.returncode==0);return p.returncode
try:
 t=time.monotonic();ch=CatBoostRanker().load_model('models/Champion_full.cbm');names=ch.feature_names_;cp=ch.get_all_params();meta=json.loads(ch.get_metadata()['params'])
 check('champion_model',ch.tree_count_==700 and len(names)==55 and len(set(names))==55 and not ch.get_cat_feature_indices() and cp['random_seed']==42 and np.isclose(cp['l2_leaf_reg'],1e-20,atol=1e-25) and meta['loss_function']=={'type':'YetiRank','params':{}})
 keys=pd.read_csv('inputs/test.csv.gz',usecols=K,dtype=typ,keep_default_na=False);check('test_size',len(keys)==979632 and keys.search_id.nunique()==29368)
 frozen=read('inputs/Champion_submission.csv');raw=read('predictions/R_RAW_test.csv.gz');s01=read('inputs/S01_submission.csv');sample=read('inputs/sample_submission.csv')
 base=align_predictions(keys,frozen).rename(columns={'score':'y42'});base['raw']=align_predictions(keys,raw).score.to_numpy();control=align_predictions(keys,s01);align_predictions(keys,sample)
 norm(base,'y42','z42');norm(base,'raw','zr');recon=base[K].copy();recon['score']=.8*base.z42+.2*base.zr;d=np.abs(recon.score.to_numpy()-control.score.to_numpy());ck['S01_reconstruction']={'max_abs':float(d.max()),'mismatch_over_1e-10':int((d>1e-10).sum()),'changed_ordered_top10':int((rank(recon)!=rank(control)).sum())};check('S01_reconstruction_valid',ck['S01_reconstruction']['mismatch_over_1e-10']==0 and ck['S01_reconstruction']['changed_ordered_top10']==0)
 pack('inputs/S01_submission.csv','diagnostics/S01_control.txt');a=Path('diagnostics/S01_control.txt');b=Path('inputs/S01_submission-top10.txt');ck['S01_repack']={'identical':a.read_bytes()==b.read_bytes(),'sha256':sha(a)};check('S01_repack_identical',ck['S01_repack']['identical']);rt['control_seconds']=time.monotonic()-t
 del base,control,recon,d,sample,raw,s01;gc.collect()
 mem('before full feature construction',7);t=time.monotonic();train=load('inputs/train.csv',names,True);check('train_dimensions',len(train)==3241272 and train.search_id.nunique()==95040 and set(train.day.unique())==set(range(5)));check('targets',train.target.value_counts().to_dict()=={0:3178626,1:61078,3:1568});rt['data_loading_seconds']=time.monotonic()-t
 t=time.monotonic();y=train.target.to_numpy(dtype=np.float64);groups=train.search_id.to_numpy();fitted=fit_idf(train[['query','title']]);x=transform(train.drop(columns='target'),fitted,names);check('train_schema',list(x.columns)==names);del train;gc.collect();rt['feature_construction_seconds']=time.monotonic()-t
 mem('before fit',4);pool=Pool(x,label=y,group_id=groups,thread_count=4);model=CatBoostRanker(**params);t=time.monotonic();fits+=1;model.fit(pool);rt['training_seconds']=time.monotonic()-t;model.save_model('models/Y2026_full.cbm');del model,pool,x,y,groups;gc.collect()
 model=CatBoostRanker().load_model('models/Y2026_full.cbm');rp=model.get_all_params();diffparams={k:{'champion':cp.get(k),'y2026':rp.get(k)} for k in sorted(set(cp)|set(rp)) if cp.get(k)!=rp.get(k)};dump('diagnostics/model_parameters.json',{'requested':params,'champion':cp,'y2026':rp,'differences':diffparams,'ordered_features':names});check('model_valid',model.tree_count_==700 and model.feature_names_==names and not model.get_cat_feature_indices() and rp['random_seed']==2026 and rp['l2_leaf_reg']==cp['l2_leaf_reg'] and set(diffparams)=={'random_seed'})
 t=time.monotonic();test=load('inputs/test.csv.gz',names,False);check('test_dimensions',len(test)==979632 and test.search_id.nunique()==29368 and set(test.day.unique())=={8,9,10,11,12});rt['data_loading_seconds']+=time.monotonic()-t
 t=time.monotonic();xt=transform(test,fitted,names);check('test_schema',list(xt.columns)==names);rt['feature_construction_seconds']+=time.monotonic()-t
 t=time.monotonic();r=model.predict(xt,thread_count=4);re=ch.predict(xt,thread_count=4);check('predictions_finite',np.isfinite(r).all() and np.isfinite(re).all());pred=test[K].copy();pred['score']=r;pred.to_csv('predictions/Y2026_test.csv.gz',index=False,float_format='%.17g');rep=test[K].copy();rep['score']=re;del xt,test,r,re;gc.collect();rt['inference_seconds']=time.monotonic()-t
 aligned=align_predictions(rep[K],frozen);d=np.abs(aligned.score.to_numpy()-rep.score.to_numpy());ck['champion_parity']={'max_abs':float(d.max()),'over_1e-10':int((d>1e-10).sum())};check('champion_parity_valid',ck['champion_parity']['over_1e-10']==0);del rep,aligned,d;gc.collect()
 t=time.monotonic();base=align_predictions(keys,frozen).rename(columns={'score':'y42'});base['y2026']=align_predictions(keys,pred).score.to_numpy();raw=read('predictions/R_RAW_test.csv.gz');base['r_raw']=align_predictions(keys,raw).score.to_numpy();del raw,pred;gc.collect()
 for col,z in [('y42','z_y42'),('y2026','z_y2026'),('r_raw','z_r_raw')]:norm(base,col,z)
 base['score']=.4*base.z_y42+.4*base.z_y2026+.2*base.z_r_raw;check('blend_finite',np.isfinite(base.score).all());base.to_csv('predictions/B_SEED2_components.csv.gz',index=False,float_format='%.17g')
 sample=read('inputs/sample_submission.csv');out=align_predictions(sample[K],base[K+['score']]);out.to_csv('submission.csv',index=False,float_format='%.17g');saved=read('submission.csv');align_predictions(keys,saved);check('roundtrip',list(saved.columns)==K+['score'] and np.array_equal(saved.score.to_numpy(),out.score.to_numpy()));ck['final']={'rows':len(saved),'searches':int(saved.search_id.nunique()),'duplicate_keys':int(saved.duplicated(K).sum()),'missing_candidates':0,'nonfinite':int((~np.isfinite(saved.score)).sum())}
 s01=read('inputs/S01_submission.csv');r1=rank(s01);r2=rank(saved);check('ranking_groups',r1.index.equals(r2.index));top1=sum(a[0]!=b[0] for a,b in zip(r1,r2));changes={'searches':len(r1),'changed_ordered_top10':int((r1!=r2).sum()),'changed_membership':sum(set(a)!=set(b) for a,b in zip(r1,r2)),'changed_top1':top1,'changed_top1_percent':100*top1/len(r1),'mean_top10_set_overlap':float(np.mean([len(set(a)&set(b))/10 for a,b in zip(r1,r2)]))};ck['ranking_changes']=changes;rt['blending_seconds']=time.monotonic()-t
 t=time.monotonic();code=pack('submission.csv','submission-top10.txt');rt['packing_seconds']=time.monotonic()-t;new=Path('submission-top10.txt');lines=new.read_text(encoding='ascii').splitlines();old=b.read_text(encoding='ascii').splitlines();check('txt_format',len(lines)==3 and lines[0]=='BOOTCAMP-TOP10-1' and bool(lines[2]));check('fingerprint_match',lines[1]==old[1]);check('payload_changed',lines[2]!=old[2]);ck['packing']={'exit_code':code,'bytes':new.stat().st_size,'sha256':sha(new),'fingerprint_match':True};status='PASS'
except Exception as e:
 status='BLOCKED' if isinstance(e,MemoryError) else 'INVALID';ck['reason']=f'{type(e).__name__}: {e}';traceback.print_exc()
finally:
 rt['end_utc']=utc();rt['total_seconds']=time.monotonic()-start;rt['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;ck['status']=status;ck['fit_calls']=fits;dump('diagnostics/validation_checks.json',ck);dump('diagnostics/runtime.json',rt)
 dump('manifest.json',{'experiment':'S02_B_SEED2','status':status,'formula':'0.40 * Z(Y42) + 0.40 * Z(Y2026) + 0.20 * Z(R_RAW)','fit_calls':fits,'requested_parameters':params,'artifacts':[str(p.relative_to(R)) for p in R.rglob('*') if p.is_file() and 'tmp/' not in str(p.relative_to(R))]})
 Path('REPORT.md').write_text('# S02 B_SEED2\n\nStatus: {}\n\nBlend: 0.40 * Z(Y42) + 0.40 * Z(Y2026) + 0.20 * Z(R_RAW).\n\nFits: {}. Training seconds: {}. Total seconds: {:.2f}. Peak RSS MiB: {:.2f}.\n\nFinal artifact: {}\n\nDetails: diagnostics/validation_checks.json, diagnostics/model_parameters.json, diagnostics/runtime.json. No upload performed.\n'.format(status,fits,rt.get('training_seconds'),rt['total_seconds'],rt['peak_rss_mib'],R/'submission-top10.txt'))
 print('STATUS',status,'FIT CALLS',fits,'REASON',ck.get('reason',''),flush=True);sys.exit(0 if status=='PASS' else 2)
