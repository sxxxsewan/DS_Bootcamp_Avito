import os, sys, time, uuid, json, resource, traceback
from pathlib import Path
from datetime import datetime, timezone

START = time.monotonic()
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '1'
RUN = Path('experiments_v4/runs/E08') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
for k in ('TMPDIR','TMP','TEMP'):
    os.environ[k] = str(RUN.resolve())
sys.path.insert(0, str(Path('experiments_v4').resolve()))
import numpy as np
import pandas as pd
from core.evaluation import align, evaluate, ranking
from core.bootstrap import compare
from core.folds import FOLDS

PATHS = {
'T2': {'Y42':'experiments_v4/runs/E00/20261213T140339Z-3fe235f7/T2_oof.csv.gz','R_RAW':'experiments_v4/runs/E02A/20261213T145558Z-be08f3aa/R_RAW_T2_oof.csv.gz','B_RAW':'experiments_v4/runs/E04A/20261213T160923Z-98023db4/T2_B_RAW_oof.csv.gz'},
'T3': {'Y42':'experiments_v4/runs/E00/20261213T140339Z-3fe235f7/T3_oof.csv.gz','R_RAW':'experiments_v4/runs/E02B/20261213T150636Z-8a488256/R_RAW_T3_oof.csv.gz','B_RAW':'experiments_v4/runs/E04B/20261213T162436Z-60561ae2/T3_B_RAW_oof.csv.gz'}}
EXPECTED={'T2':(618995,18349,5958),'T3':(628634,18301,5938),'T23':(1247629,36650,11896)}
REF={'Y42':[.30110971,.29071460,.29592089],'R_RAW':[.29788492,.28831565,.29310833],'B_RAW':[.30270174,.29252218,.29762052]}
MODELS=('Y42','R_RAW','B_RAW','B_R35')
checks={}
def check(name, condition, details=None):
    checks[name]={'pass':bool(condition),'details':details}
    if not condition: raise ValueError('Validation failed: '+name)
def dump(name, obj):
    with (RUN/name).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False)
def read(path):
    return pd.read_csv(path,dtype={'search_id':str,'item_id':str,'day':'int64','target':'int64','score':'float64'},keep_default_na=False,float_precision='round_trip')
def norm(labels,s):
    s=pd.Series(np.asarray(s,dtype=np.float64)); g=s.groupby(labels.search_id.reset_index(drop=True),sort=False); mean=g.transform('mean'); std=g.transform(lambda x:x.std(ddof=0)); z=(s-mean)/std.clip(lower=1e-8); z[std.eq(0)]=0
    check('normalization_'+str(len(checks)),np.isfinite(z).all()); return z.to_numpy()
def pred(frame, model):
    return frame[['search_id','item_id','day','target',model]].rename(columns={model:'score'})
def main():
    frames={}; errors={}
    for fold in ('T2','T3'):
        raw=read(PATHS[fold]['Y42']); check(fold+'_schema_Y42',list(raw.columns)==['search_id','item_id','day','target','score'])
        labels=raw[['search_id','item_id','day','target']]; frame=align(labels,raw).rename(columns={'score':'Y42'})
        check(fold+'_temporal',set(frame.day.unique())==set(FOLDS[fold][1]) and max(FOLDS[fold][0])<min(FOLDS[fold][1]))
        for model in ('R_RAW','B_RAW'):
            other=read(PATHS[fold][model]); check(fold+'_schema_'+model,list(other.columns)==['search_id','item_id','day','target','score'])
            aligned=align(labels,other); check(fold+'_alignment_'+model,aligned[['search_id','item_id','day','target']].equals(frame[['search_id','item_id','day','target']]))
            frame[model]=aligned.score.to_numpy()
        zy=norm(labels,frame.Y42); zr=norm(labels,frame.R_RAW)
        errors[fold]=float(np.max(np.abs(.80*zy+.20*zr-frame.B_RAW.to_numpy())))
        check(fold+'_reconstruction',errors[fold]<=1e-10,errors[fold])
        frame['B_R35']=.65*zy+.35*zr
        out=pred(frame,'B_R35'); path=RUN/(fold+'_B_R35_oof.csv.gz')
        out.to_csv(path,index=False,float_format='%.17g',mode='x',compression='gzip')
        restored=read(path); verified=align(labels,restored)
        check(fold+'_roundtrip',np.array_equal(verified.score.to_numpy(),out.score.to_numpy()) and list(restored.columns)==list(out.columns))
        frames[fold]=frame
        print('Prepared',fold,flush=True)
    check('disjoint_searches',not frames['T2'].search_id.isin(frames['T3'].search_id).any())
    frames['T23']=pd.concat([frames['T2'],frames['T3']],ignore_index=True)
    metrics=[]; groups={}
    for fold in ('T2','T3','T23'):
        frame=frames[fold]; labels=frame[['search_id','item_id','day','target']]
        for model in MODELS:
            summary,g=evaluate(labels,pred(frame,model)); groups[fold,model]=g
            check(fold+'_'+model+'_dimensions',tuple(summary[k] for k in ('rows','search_groups','evaluated_groups'))==EXPECTED[fold],summary)
            if model in REF: check(fold+'_'+model+'_reference',abs(summary['ndcg']-REF[model][('T2','T3','T23').index(fold)])<=1e-7,summary['ndcg'])
            metrics.append({'fold':fold,'model':model,**summary})
        print('Evaluated',fold,flush=True)
    metrics=pd.DataFrame(metrics); metrics.to_csv(RUN/'metrics.csv',index=False,mode='x',float_format='%.17g')
    f=frames['T23']; summary,paired=compare(f[['search_id','item_id','day','target']],pred(f,'B_RAW'),pred(f,'B_R35'),repetitions=10000,seed=42,batch=32)
    dump('bootstrap_details.json',summary)
    comparisons=[]
    for fold,v in [('T2',summary['by_day']['2']),('T3',summary['by_day']['3']),('T23',summary)]:
        comparisons.append({'fold':fold,'comparison':'B_R35 minus B_RAW',**{k:v[k] for k in ('groups','baseline','challenger','delta','improved','degraded','unchanged')},'ci_lower':v['ci95'][0],'ci_upper':v['ci95'][1]})
    comp=pd.DataFrame(comparisons); comp.to_csv(RUN/'paired_comparisons.csv',index=False,mode='x',float_format='%.17g')
    segments=[]; changes=[]
    for fold in ('T2','T3','T23'):
        f=frames[fold]; a=groups[fold,'B_RAW'].dropna(subset=['ndcg']); b=groups[fold,'B_R35'].dropna(subset=['ndcg']); check(fold+'_paired_ids',a.index.equals(b.index))
        pos=f.target.gt(0).groupby(f.search_id).sum().reindex(a.index); contact=f.target.eq(3).groupby(f.search_id).any().reindex(a.index); delta=b.ndcg-a.ndcg
        recovered=int((a.ndcg.eq(0)&b.ndcg.gt(0)).sum()); newly=int((a.ndcg.gt(0)&b.ndcg.eq(0)).sum())
        for name,mask in [('single_positive',pos.eq(1)),('multiple_positive',pos.ge(2)),('contact',contact)]:
            segments.append({'fold':fold,'segment':name,'searches':int(mask.sum()),'mean_delta':float(delta[mask].mean()) if mask.any() else None,'recovered_zero':recovered,'newly_zero':newly,'net_zero_reduction':recovered-newly})
        tops=[]
        for model in ('B_RAW','B_R35'):
            r=ranking(pred(f,model)); r=r[r.search_id.isin(a.index)]; r=r[r.groupby('search_id',sort=False).cumcount()<10]
            top1=r.groupby('search_id',sort=False).item_id.first(); members=r.groupby('search_id',sort=False).item_id.agg(lambda x:tuple(sorted(x)))
            tops.append((top1,members))
        n1=int(tops[0][0].ne(tops[1][0]).sum()); n10=int(tops[0][1].ne(tops[1][1]).sum()); n=len(a)
        changes.append({'fold':fold,'evaluated_searches':n,'changed_top1':n1,'fraction_top1':n1/n,'changed_top10_membership':n10,'fraction_top10_membership':n10/n})
    seg=pd.DataFrame(segments); seg.to_csv(RUN/'segment_metrics.csv',index=False,mode='x',float_format='%.17g')
    change=pd.DataFrame(changes); change.to_csv(RUN/'ranking_changes.csv',index=False,mode='x',float_format='%.17g')
    report='# E08: fixed regression-weight challenger\n\nPrediction only; no model fits. No automatic promotion.\n\nReconstruction max absolute errors: '+str(errors)+'\n'
    for title,table in [('NDCG@10',metrics),('Paired bootstrap',comp),('Segments and zero transitions (fold totals repeated)',seg),('Ranking changes',change)]:
        report+='\n## '+title+'\n\n```\n'+table.to_string(index=False,float_format=lambda x:f'{x:.8f}')+'\n```\n'
    (RUN/'REPORT.md').write_text(report)
    return errors

status='FAIL'; reason=None; errors={}
print('RUN',RUN,flush=True)
try:
    errors=main(); status='PASS'
except Exception as exc:
    reason=repr(exc); traceback.print_exc()
finally:
    runtime={'total_seconds':time.monotonic()-START,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump('validation_checks.json',checks); dump('runtime.json',runtime)
    dump('manifest.json',{'status':status,'reason':reason,'run':str(RUN),'input_paths':PATHS,'implementation_references':['experiments_v4/runners/e02c_regression_blend.py','experiments_v4/runners/e06b_matching_regression.py'],'utilities':['experiments_v4/core/evaluation.py','experiments_v4/core/bootstrap.py','experiments_v4/core/folds.py'],'coefficients':{'B_RAW':[0.8,0.2],'B_R35':[0.65,0.35]},'reconstruction_max_abs':errors,'model_fits':0,'runtime':runtime,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__})
    print(status,reason,'runtime',runtime,flush=True)
sys.exit(0 if status=='PASS' else 1)
