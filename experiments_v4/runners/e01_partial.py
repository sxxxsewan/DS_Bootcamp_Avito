"""Partial E01: control verification and compact target/rank diagnostics, T2/T3 only."""
import os
os.environ.update({k:'4' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']})
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from experiments_v4.core.evaluation import evaluate, DISCOUNT

ROOT=Path('experiments_v4/runs/E00/20261213T140339Z-3fe235f7')
OUT=Path('experiments_v4/runs/E01/partial')
OUT.mkdir(parents=True,exist_ok=True)
types={'search_id':str,'item_id':str}
chunks=[]
for c in pd.read_csv('data/train.csv',usecols=['search_id','item_id','day','target','pctr'],dtype=types,chunksize=250000):
    chunks.append(c[c.day.isin([2,3])])
raw=pd.concat(chunks,ignore_index=True); del chunks
frames=[]
for day in (2,3):
    p=pd.read_csv(ROOT/f'T{day}_oof.csv.gz',dtype=types)
    l=raw.loc[raw.day.eq(day),['search_id','item_id','day','target']]
    m,_=evaluate(l,p)
    assert abs(m['ndcg']-{2:.301110,3:.290715}[day])<5e-7
    assert m['evaluated_groups']=={2:5958,3:5938}[day]
    frames.append(p)
p=pd.concat(frames,ignore_index=True)
m,_=evaluate(raw[['search_id','item_id','day','target']],p)
assert abs(m['ndcg']-.295921)<5e-7 and m['evaluated_groups']==11896
f=p.merge(raw[['search_id','item_id','pctr']],on=['search_id','item_id'],validate='one_to_one')
assert len(f)==len(raw) and f.pctr.notna().all()
controls=[]; structures=[]; buckets=[]
for name,day in [('T2',2),('T3',3),('T23',None)]:
    x=f if day is None else f[f.day.eq(day)]
    labels=x[['search_id','item_id','day','target']]
    a,search=evaluate(labels,x)
    b,_=evaluate(labels,x.rename(columns={'score':'champion','pctr':'score'}))
    controls.append(dict(fold=name,searches=a['evaluated_groups'],champion=a['ndcg'],pctr=b['ndcg'],delta=a['ndcg']-b['ndcg']))
    z=x.sort_values(['search_id','score','item_id'],ascending=[True,False,True]).copy()
    z['rank']=z.groupby('search_id',sort=False).cumcount()+1
    z=z.join(search[['idcg','ndcg']],on='search_id')
    z=z[z.idcg.gt(0)].copy(); z['mass']=z.target/z.idcg
    z['contribution']=np.where(z['rank']<=10,z.mass/np.log2(z['rank']+1),0)
    pos=z[z.target.gt(0)].copy(); n=a['evaluated_groups']
    assert np.isclose(pos.contribution.sum()/n,a['ndcg'])
    g=z.groupby('search_id',sort=False).agg(candidates=('target','size'),positives=('target',lambda s:(s>0).sum()),contacts=('target',lambda s:(s==3).sum()),ndcg=('ndcg','first'),idcg=('idcg','first'))
    g['segment']=np.select([(g.positives==1)&(g.contacts==0),(g.positives==1)&(g.contacts==1),(g.positives>1)&(g.contacts==0),(g.positives>1)&(g.contacts==1),(g.positives>1)&(g.contacts>=2)],['one target=1','one target=3','multiple all target=1','multiple one target=3','multiple >=2 target=3'],default='INVALID')
    assert not g.segment.eq('INVALID').any() and len(g)==n
    total_loss=(1-g.ndcg).sum()
    for segment,s in g.groupby('segment',sort=True):
        structures.append(dict(fold=name,segment=segment,searches=len(s),coverage=len(s)/n,champion_ndcg=s.ndcg.mean(),mean_idcg=s.idcg.mean(),mean_candidates=s.candidates.mean(),mean_positives=s.positives.mean(),absolute_loss=(1-s.ndcg).sum()/n,relative_loss=(1-s.ndcg).sum()/total_loss))
    pos['bucket']=pd.cut(pos['rank'],[0,1,3,5,10,15,20,30,np.inf],labels=['1','2-3','4-5','6-10','11-15','16-20','21-30','31+'])
    for target in ('all',1,3):
        sub=pos if target=='all' else pos[pos.target.eq(target)]
        for bucket in ['1','2-3','4-5','6-10','11-15','16-20','21-30','31+']:
            v=sub[sub.bucket.eq(bucket)]
            buckets.append(dict(fold=name,target=target,bucket=bucket,count=len(v),candidate_share=len(v)/len(sub),gain_share=v.target.sum()/sub.target.sum(),mass_share=v.mass.sum()/sub.mass.sum(),contribution=v.contribution.sum()/n))
    assert sum(t['count'] for t in buckets if t['fold']==name and t['target']=='all')==len(pos)
pd.DataFrame(controls).to_csv(OUT/'controls.csv',index=False)
pd.DataFrame(structures).to_csv(OUT/'target_structure.csv',index=False)
pd.DataFrame(buckets).to_csv(OUT/'positive_rank_distribution.csv',index=False)
print(pd.DataFrame(controls).to_string(index=False))
