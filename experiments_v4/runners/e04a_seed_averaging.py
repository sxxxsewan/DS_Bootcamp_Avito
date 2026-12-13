"""E04-A: fixed, one-fit T2 seed averaging experiment."""
import os, sys, time
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
START = time.monotonic(); START_UTC = datetime.now(timezone.utc).isoformat()
V4 = Path(__file__).resolve().parents[1]; ROOT = V4.parent
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
RUN = V4 / 'runs' / 'E04A' / RUN_ID
RUN.mkdir(parents=True, exist_ok=False); (RUN / 'tmp').mkdir()
THREADS = ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
for k in THREADS: os.environ[k] = '1'
for k in ('TMPDIR','TMP','TEMP'): os.environ[k] = str(RUN / 'tmp')
sys.path.insert(0, str(V4)); sys.dont_write_bytecode = True
import gc, json, resource, traceback
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRanker, Pool
from core.champion import fit_idf, transform
from core.evaluation import KEY, LABELS, validate_keys, align, evaluate, ranking
from core.bootstrap import compare
from core.folds import FOLDS, check_grouping
BASE = V4 / 'runs/E00/20261213T140339Z-3fe235f7'
REG = V4 / 'runs/E02A/20261213T145558Z-be08f3aa/R_RAW_T2_oof.csv.gz'
checks = {}; timing = {'utc_start': START_UTC, 'memory_checks': [], 'phase_durations': {}}; fits = 0; status = 'FAILED'; reason = ''; projection = None

def dump(name, obj):
    with (RUN / name).open('x') as f: json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')
def check(name, ok, actual=None):
    checks[name] = {'status': 'PASS' if bool(ok) else 'FAIL', 'actual': actual}
    if not ok: raise ValueError(name + ': ' + str(actual))
def memory(phase, required):
    avail = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))) * 1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            for level in (leaf, *leaf.parents):
                lim, cur = level/'memory.max', level/'memory.current'
                if lim.is_file() and cur.is_file() and lim.read_text().strip() != 'max': avail = min(avail, max(0, int(lim.read_text())-int(cur.read_text())))
    gib = avail / 2**30; timing['memory_checks'].append(dict(phase=phase, available_gib=gib, required_gib=required)); print(phase, gib, flush=True)
    check('memory_'+phase, gib >= required, gib)
def read_oof(path, labels):
    p = pd.read_csv(path, dtype=dict.fromkeys(KEY,'str'), keep_default_na=False, float_precision='round_trip')
    check('schema_'+path.name, list(p.columns)==LABELS+['score'], list(p.columns))
    return align(labels,p)
def norm(frame, scores):
    s = pd.Series(np.asarray(scores,dtype=np.float64)); g = s.groupby(frame.search_id.reset_index(drop=True),sort=False)
    mean = g.transform('mean'); std = g.transform(lambda x: x.std(ddof=0)); z = (s-mean)/std.clip(lower=1e-8); z[std.eq(0)] = 0
    check('normalization_'+str(len(checks)), np.isfinite(z).all() and z[std.eq(0)].eq(0).all(), {'constant_rows':int(std.eq(0).sum())})
    return z.to_numpy()
def main():
    global fits, status, projection
    cfg = json.loads((V4/'configs/champion.json').read_text())['training']
    expected = dict(iterations=700, learning_rate=.05, depth=7, loss_function='YetiRank', random_seed=42, task_type='CPU', thread_count=4, allow_writing_files=False, use_best_model=False, verbose=False)
    check('constructor',cfg==expected,cfg); new = dict(cfg,random_seed=2026)
    diff = {k:[cfg.get(k),new.get(k)] for k in cfg.keys()|new.keys() if cfg.get(k)!=new.get(k)}
    check('constructor_difference',diff=={'random_seed':[42,2026]},diff); dump('training_config.json',{'Y42':cfg,'Y2026':new,'differences':diff})
    frozen = CatBoostRanker().load_model(str(BASE/'T2_champion.cbm')); names=frozen.feature_names_
    check('frozen_schema',len(names)==len(set(names))==55 and not frozen.get_cat_feature_indices() and frozen.tree_count_==700, {'features':len(names),'trees':frozen.tree_count_})
    check('fold',FOLDS['T2']==((0,1),(2,)),FOLDS['T2']); memory('before feature construction',4.5)
    t=time.monotonic(); projection=KEY+names[:16]+['query','title','target']
    types={x:'float64' for x in names[:16]} | dict.fromkeys(KEY,'str') | {'day':'int8','target':'int8','query':'str','title':'str'}
    parts=[p.loc[p.day.isin((0,1,2))] for p in pd.read_csv(ROOT/'data/train.csv',usecols=projection,dtype=types,chunksize=100000)]
    raw=pd.concat(parts,ignore_index=True); del parts
    train=raw.loc[raw.day.isin((0,1))].sort_values('search_id',kind='stable'); valid=raw.loc[raw.day.eq(2)].sort_values('search_id',kind='stable'); del raw; gc.collect()
    for name, frame, rows, groups, days in [('train',train,1346832,39306,[0,1]),('validation',valid,618995,18349,[2])]:
        validate_keys(frame); check_grouping(frame)
        actual=[len(frame),int(frame.search_id.nunique()),sorted(map(int,frame.day.unique()))]
        check(name+'_dimensions',actual==[rows,groups,days],actual)
        check(name+'_labels',frame.target.isin([0,1,3]).all() and frame.groupby('search_id',sort=False).day.nunique().eq(1).all())
    check('temporal_isolation',not train.search_id.isin(valid.search_id).any() and train.day.max()<valid.day.min())
    labels=valid[LABELS].copy().reset_index(drop=True); timing['phase_durations']['loading']=time.monotonic()-t
    t=time.monotonic(); y42=read_oof(BASE/'T2_oof.csv.gz',labels); reg=read_oof(REG,labels)
    preds={'Y42':y42,'R_RAW':reg}; metrics={}; groups={}
    for name in preds:
        metrics[name],groups[name]=evaluate(labels,preds[name]); check(name+'_control',metrics[name]['evaluated_groups']==5958 and abs(metrics[name]['ndcg']-{'Y42':.301110,'R_RAW':.297885}[name])<=1e-6,metrics[name])
    zy=norm(labels,y42.score); zr=norm(labels,reg.score)
    preds['B_RAW']=labels.assign(score=.8*zy+.2*zr); metrics['B_RAW'],groups['B_RAW']=evaluate(labels,preds['B_RAW'])
    check('B_RAW_control',metrics['B_RAW']['evaluated_groups']==5958 and abs(metrics['B_RAW']['ndcg']-.302702)<=1e-6,metrics['B_RAW']); timing['phase_durations']['controls']=time.monotonic()-t
    t=time.monotonic(); fitted=fit_idf(train[['query','title']]); x=transform(valid.drop(columns='target'),fitted,names)
    check('validation_schema',list(x.columns)==names); reproduced=align(labels,valid[KEY].assign(score=frozen.predict(x,thread_count=4)))
    d=np.abs(reproduced.score.to_numpy()-y42.score.to_numpy()); parity={'rows':len(d),'exact_equal':int((d==0).sum()),'max_abs_difference':float(d.max()),'mean_abs_difference':float(d.mean()),'above_1e-10':int((d>1e-10).sum())}
    check('full_prediction_parity',len(d)==618995 and parity['above_1e-10']==0,parity); del x,reproduced,d; gc.collect(); timing['phase_durations']['idf_parity']=time.monotonic()-t
    t=time.monotonic(); x=transform(train.drop(columns='target'),fitted,names); pool=Pool(x,label=train.target,group_id=train.search_id,thread_count=4)
    check('pool_schema',pool.get_feature_names()==names); del x,train; gc.collect(); timing['phase_durations']['training_features']=time.monotonic()-t
    memory('before training',4.0); model=CatBoostRanker(**new); t=time.monotonic(); fits=1; print('Starting the single permitted fit',flush=True); model.fit(pool); timing['training_seconds']=time.monotonic()-t
    model.save_model(str(RUN/'Y2026.cbm')); del model,pool; gc.collect(); model=CatBoostRanker().load_model(str(RUN/'Y2026.cbm'))
    a,b=frozen.get_all_params(),model.get_all_params(); differences={k:{'Y42':a.get(k,'<missing>'),'Y2026':b.get(k,'<missing>')} for k in a.keys()|b.keys() if k not in a or k not in b or a[k]!=b[k]}
    metadata={n:json.loads(m.get_metadata()['params']) for n,m in [('Y42',frozen),('Y2026',model)]}; histories={n:json.loads(m.get_metadata()['training'])['metrics']['test_metrics_history'] for n,m in [('Y42',frozen),('Y2026',model)]}
    audit={'Y42':a,'Y2026':b,'differences':differences,'thread_counts':{k:v['system_options']['thread_count'] for k,v in metadata.items()},'test_histories':histories,'tree_counts':[frozen.tree_count_,model.tree_count_]}; dump('effective_parameters.json',audit)
    check('effective_parameters',set(differences)=={'random_seed'} and a['l2_leaf_reg']==b['l2_leaf_reg'] and np.isclose(a['l2_leaf_reg'],1e-20,rtol=1e-6,atol=0) and np.isclose(b['learning_rate'],.05,atol=1e-8,rtol=0) and b['depth']==7 and b['iterations']==700 and b['random_seed']==2026 and model.tree_count_==700 and model.feature_names_==names and not model.get_cat_feature_indices() and all(v==4 for v in audit['thread_counts'].values()) and all(not v for v in histories.values()),differences)
    t=time.monotonic(); x=transform(valid.drop(columns='target'),fitted,names); scores=model.predict(x,thread_count=4); del x,valid,fitted; gc.collect()
    out=labels.assign(score=scores); out.to_csv(RUN/'T2_Y2026_oof.csv.gz',index=False,mode='x',compression='gzip'); preds['Y2026']=read_oof(RUN/'T2_Y2026_oof.csv.gz',labels)
    check('Y2026_roundtrip',np.array_equal(scores,preds['Y2026'].score.to_numpy())); del scores,out
    zn=norm(labels,preds['Y2026'].score)
    preds['Y_AVG2']=labels.assign(score=.5*zy+.5*zn); preds['B_SEED2']=labels.assign(score=.4*zy+.4*zn+.2*zr)
    for name in ('Y_AVG2','B_RAW','B_SEED2'):
        path=RUN/f'T2_{name}_oof.csv.gz'; preds[name].to_csv(path,index=False,mode='x',compression='gzip'); p=read_oof(path,labels); check(name+'_roundtrip',np.array_equal(p.score.to_numpy(),preds[name].score.to_numpy())); preds[name]=p
    for name in ('Y2026','Y_AVG2','B_RAW','B_SEED2'):
        metrics[name],groups[name]=evaluate(labels,preds[name]); check(name+'_evaluated',metrics[name]['evaluated_groups']==5958,metrics[name])
    ids=groups['Y42'].dropna(subset=['ndcg']).index
    check('evaluated_ids',len(ids)==5958 and all(groups[n].dropna(subset=['ndcg']).index.equals(ids) for n in groups))
    rows=[]
    for n in ('Y42','Y2026','Y_AVG2','R_RAW','B_RAW','B_SEED2'):
        m=metrics[n]; v=groups[n].loc[ids,'ndcg']; rows.append(dict(model=n,ndcg=m['ndcg'],delta_vs_Y42=m['ndcg']-metrics['Y42']['ndcg'],delta_vs_B_RAW=m['ndcg']-metrics['B_RAW']['ndcg'],evaluated_searches=len(v),zero_count=int(v.eq(0).sum()),zero_rate=float(v.eq(0).mean())))
    pd.DataFrame(rows).to_csv(RUN/'metrics.csv',index=False,mode='x')
    paired=pd.DataFrame({'day':groups['Y42'].loc[ids,'day']},index=ids); positive=labels.target.gt(0).groupby(labels.search_id).sum(); paired['positive_count']=positive.reindex(ids); paired['segment']=np.where(paired.positive_count==1,'SINGLE_POSITIVE','MULTIPLE_POSITIVE')
    for n in ('Y42','Y2026','Y_AVG2','B_RAW','B_SEED2'): paired[n]=groups[n].loc[ids,'ndcg']
    for col,a0,b0 in [('delta_seed','Y42','Y2026'),('delta_ranker_average','Y42','Y_AVG2'),('delta_primary','B_RAW','B_SEED2')]: paired[col]=paired[b0]-paired[a0]
    summaries={}; comparisons=[]
    for base,alt in [('B_RAW','B_SEED2'),('Y42','Y_AVG2'),('Y42','Y2026')]:
        s,p=compare(labels,preds[base],preds[alt],repetitions=10000,seed=42,batch=32); key=alt+' minus '+base; summaries[key]=s
        check('bootstrap_'+key,len(p)==5958 and p.index.is_unique and p.index.equals(ids) and s['improved']+s['degraded']+s['unchanged']==5958 and np.isclose(s['delta'],metrics[alt]['ndcg']-metrics[base]['ndcg'],atol=1e-14,rtol=0),s)
        comparisons.append(dict(comparison=key,baseline=s['baseline'],challenger=s['challenger'],signed_delta=s['delta'],lower=s['ci95'][0],upper=s['ci95'][1],improved=s['improved'],degraded=s['degraded'],unchanged=s['unchanged']))
    dump('bootstrap_details.json',summaries); pd.DataFrame(comparisons).to_csv(RUN/'paired_comparisons.csv',index=False,mode='x'); paired.rename_axis('search_id').reset_index().to_csv(RUN/'paired_searches.csv.gz',index=False,mode='x',compression='gzip')
    segments=[]
    for seg,count in [('SINGLE_POSITIVE',3172),('MULTIPLE_POSITIVE',2786)]:
        p=paired[paired.segment.eq(seg)]; check('segment_'+seg,len(p)==count,len(p)); r={'segment':seg,'searches':len(p),'share':len(p)/5958}
        for n in ('Y42','Y2026','Y_AVG2','B_RAW','B_SEED2'): r[n]=float(p[n].mean())
        r.update(delta_seed=r['Y2026']-r['Y42'],delta_ranker_average=r['Y_AVG2']-r['Y42'],delta_primary=r['B_SEED2']-r['B_RAW'],weighted_primary=(len(p)/5958)*(r['B_SEED2']-r['B_RAW'])); segments.append(r)
    check('segment_reconstruction',sum(r['searches'] for r in segments)==5958 and all(np.isclose(sum(r['share']*r[n] for r in segments),metrics[n]['ndcg'],atol=1e-14,rtol=0) for n in ('Y42','Y2026','Y_AVG2','B_RAW','B_SEED2')) and np.isclose(sum(r['weighted_primary'] for r in segments),metrics['B_SEED2']['ndcg']-metrics['B_RAW']['ndcg'],atol=1e-14,rtol=0))
    pd.DataFrame(segments).to_csv(RUN/'segment_metrics.csv',index=False,mode='x')
    diversity=[]
    for base,alt in [('Y42','Y2026'),('B_RAW','B_SEED2')]:
        tops={}
        for n in (base,alt):
            ranked=ranking(preds[n]); ranked=ranked[ranked.search_id.isin(ids)]; top=ranked[ranked.groupby('search_id',sort=False).cumcount()<10]; tops[n]=top.groupby('search_id',sort=False).item_id.agg(tuple).reindex(ids)
        overlap=np.array([len(set(a0)&set(b0))/len(a0) for a0,b0 in zip(tops[base],tops[alt])]); ordered=np.array([a0==b0 for a0,b0 in zip(tops[base],tops[alt])]); membership=np.array([set(a0)!=set(b0) for a0,b0 in zip(tops[base],tops[alt])]); top1=np.array([a0[0]!=b0[0] for a0,b0 in zip(tops[base],tops[alt])])
        f=pd.DataFrame({'search_id':labels.search_id,'a':preds[base].score,'b':preds[alt].score}); f=f[f.search_id.isin(ids)]; corr=f.groupby('search_id',sort=False)[['a','b']].corr().loc[(slice(None),'a'),'b'].droplevel(1).dropna()
        z0=paired[base].eq(0); z1=paired[alt].eq(0); recovered=int((z0&~z1).sum()); newly=int((~z0&z1).sum()); net=recovered-newly
        check('zero_complementarity_'+alt,net==int(z0.sum()-z1.sum()) and np.isfinite(overlap).all())
        diversity.append(dict(comparison=alt+' versus '+base,mean_top10_overlap=float(overlap.mean()),identical_ordered_top10_fraction=float(ordered.mean()),changed_membership_fraction=float(membership.mean()),changed_top1_fraction=float(top1.mean()),mean_within_search_correlation=float(corr.mean()),valid_correlation_searches=len(corr),baseline_zero=int(z0.sum()),challenger_zero=int(z1.sum()),recovered_zero=recovered,newly_zero=newly,both_zero=int((z0&z1).sum()),net_zero_reduction=net))
    pd.DataFrame(diversity).to_csv(RUN/'diversity.csv',index=False,mode='x'); timing['phase_durations']['prediction_evaluation_diagnostics']=time.monotonic()-t
    dump('validation_checks.json',checks)
    report='# E04-A — controlled YetiRank seed averaging\n\nObjective: evaluate one independently seeded YetiRank component on T2. B_RAW = 0.80 Z(Y42) + 0.20 Z(R_RAW).\n\n'
    for title,content in [('Frozen metric controls',str({n:metrics[n] for n in ('Y42','R_RAW','B_RAW')})),('Full frozen prediction parity',str(parity)),('Constructor and effective parameter comparison',str(diff)+'\n\n'+str(differences)+'\n\nComplete dictionaries: effective_parameters.json.'),('Main metrics',pd.DataFrame(rows).to_string(index=False)),('Primary and secondary paired bootstrap',pd.DataFrame(comparisons).to_string(index=False)),('Seed diversity',pd.DataFrame(diversity).to_string(index=False)),('Positive-count segments',pd.DataFrame(segments).to_string(index=False)),('Validation checks','All checks passed; see validation_checks.json.'),('Runtime and memory',f"Training: {timing['training_seconds']:.2f} seconds. See runtime.json for total time and peak RSS."),('Limitations','Single T2 fold and one additional seed do not establish seed stability or leaderboard improvement. No seed selection or new Champion is declared.')]: report+='## '+title+'\n\n'+content+'\n\n'
    (RUN/'REPORT.md').write_text(report); status='PASS'
try: main()
except Exception as exc:
    status='BLOCKED' if isinstance(exc,MemoryError) or str(exc).startswith('memory_') else 'FAILED'; reason=str(exc); traceback.print_exc()
finally:
    timing.update(utc_finish=datetime.now(timezone.utc).isoformat(),total_seconds=time.monotonic()-START,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if not (RUN/'validation_checks.json').exists(): dump('validation_checks.json',checks)
    dump('runtime.json',timing)
    if status!='PASS': (RUN/'REPORT.md').write_text(f'# E04-A: {status}\n\nReason: {reason}\n\nModel fits started: {fits}. See validation_checks.json and runtime.json.\n')
    inventory=sorted(p.name for p in RUN.iterdir() if p.is_file())+['manifest.json']
    dump('manifest.json',{'run_id':RUN_ID,'technical_status':status,'reason':reason,'model_seed':2026,'new_model_fits':fits,'formulas':{'Y_AVG2':'.50 Z(Y42) + .50 Z(Y2026)','B_RAW':'.80 Z(Y42) + .20 Z(R_RAW)','B_SEED2':'.40 Z(Y42) + .40 Z(Y2026) + .20 Z(R_RAW)'},'frozen_inputs':[str(BASE/'T2_champion.cbm'),str(BASE/'T2_oof.csv.gz'),str(REG)],'raw_data':str(ROOT/'data/train.csv'),'permitted_projection':projection,'python':sys.version,'dependencies':{'catboost':catboost.__version__,'numpy':np.__version__,'pandas':pd.__version__},'threads':{k:os.environ[k] for k in THREADS},'catboost_threads':4,'artifacts':inventory})
    print(status,reason,'Run:',RUN,flush=True)
