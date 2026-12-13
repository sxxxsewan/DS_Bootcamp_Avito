#!/usr/bin/env python3
"""E01-C: fixed, development-only Champion/pCTR diagnostics."""
import hashlib, json, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from experiments_v4.core.evaluation import evaluate, ranking, DISCOUNT, validate_keys
from experiments_v4.core.bootstrap import compare

ROOT = Path('experiments_v4/runs/E00/20261213T140339Z-3fe235f7')
INPUTS = [ROOT/'T2_oof.csv.gz', ROOT/'T3_oof.csv.gz', Path('experiments_v4/core/evaluation.py'), Path('experiments_v4/core/bootstrap.py')]
OUT = Path('experiments_v4/runs/E01C') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
OUT.mkdir(parents=True, exist_ok=False)
start = time.monotonic()
checks = {}
def check(name, condition):
    checks[name] = bool(condition)
    if not condition:
        raise AssertionError(name)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()
def ranked(frame, col):
    x = ranking(frame.rename(columns={col:'score'})[['search_id','item_id','target','score']]).copy()
    x['rank'] = x.groupby('search_id',sort=False).cumcount()+1
    return x

def main():
    # Hash only the permitted inputs; outputs never overwrite existing artifacts.
    before = {str(p): digest(p) for p in INPUTS}
    dtype={'search_id':str,'item_id':str}
    pred = pd.concat([pd.read_csv(ROOT/f'T{d}_oof.csv.gz',dtype=dtype,keep_default_na=False) for d in (2,3)],ignore_index=True)
    check('prediction_days', set(pred.day)=={2,3})
    parts=[]
    for chunk in pd.read_csv('data/train.csv',usecols=['day','search_id','item_id','pctr'],dtype=dtype,keep_default_na=False,chunksize=250000):
        parts.append(chunk.loc[chunk.day.isin([2,3])])
    raw=pd.concat(parts,ignore_index=True); del parts
    raw['pctr']=pd.to_numeric(raw.pctr,errors='raise')
    validate_keys(pred); validate_keys(raw)
    f=pred.merge(raw,on=['search_id','item_id'],how='outer',indicator=True,validate='one_to_one',suffixes=('','_raw'))
    check('exact_candidate_key_and_day_alignment', f['_merge'].eq('both').all() and f.day.eq(f.day_raw).all())
    check('pctr_finite',np.isfinite(f.pctr).all())
    f=f.drop(columns=['_merge','day_raw']).rename(columns={'score':'champion'})
    labels=f[['search_id','item_id','day','target']]
    def prediction(col): return f[['search_id','item_id',col]].rename(columns={col:'score'})
    cm, cs=evaluate(labels,prediction('champion'))
    pm, ps=evaluate(labels,prediction('pctr'))
    s=cs[['day','idcg','ndcg']].rename(columns={'ndcg':'champion'}).join(ps.ndcg.rename('pctr'))
    s=s[s.idcg.gt(0)].copy()
    for fold,day,n,c,p in [('T2',2,5958,.301110,.281075),('T3',3,5938,.290715,.262061),('T23',None,11896,.295921,.271584)]:
        q=s if day is None else s[s.day.eq(day)]
        check(f'{fold}_controls',len(q)==n and abs(q.champion.mean()-c)<.0000005 and abs(q.pctr.mean()-p)<.0000005)
    print('Controls and alignment passed',flush=True)
    counts=f.groupby('search_id').agg(candidate_count=('item_id','size'),positive_count=('target',lambda x: x.gt(0).sum()))
    s=s.join(counts)
    check('T23_positive_segments', (s.positive_count.eq(1).sum()==6371 and s.positive_count.gt(1).sum()==5525))
    a=ranked(f,'champion'); b=ranked(f,'pctr')
    for name,r in [('champion',a),('pctr',b)]:
        first=r[r.target.gt(0)].groupby('search_id')['rank'].min()
        s[name+'_first_positive_rank']=first
    a10=a[a['rank'].le(10)]; b10=b[b['rank'].le(10)]
    top1=a[a['rank'].eq(1)].set_index('search_id').item_id.eq(b[b['rank'].eq(1)].set_index('search_id').item_id)
    s['top1_agreement']=top1
    for k in (3,10):
        overlap=a[a['rank'].le(k)][['search_id','item_id']].merge(b[b['rank'].le(k)][['search_id','item_id']],on=['search_id','item_id']).groupby('search_id').size()
        s[f'overlap{k}']=overlap.reindex(s.index,fill_value=0)/np.minimum(k,s.candidate_count)
    # The full-search IDCG from the official evaluator remains the denominator.
    def oracle(top):
        ordered=top.sort_values(['search_id','target','item_id'],ascending=[True,False,True]).copy()
        pos=ordered.groupby('search_id',sort=False).cumcount().to_numpy()
        return (ordered.loc[pos<10,'target']*DISCOUNT[pos[pos<10]]).groupby(ordered.loc[pos<10,'search_id']).sum().reindex(s.index,fill_value=0)/s.idcg
    union=pd.concat([a10[['search_id','item_id','target']],b10[['search_id','item_id','target']]]).drop_duplicates(['search_id','item_id'])
    s['champion_oracle']=oracle(a10); s['union_oracle']=oracle(union)
    s['union_count']=union.groupby('search_id').size()
    added=b10[b10.target.gt(0)].merge(a10[['search_id','item_id']],on=['search_id','item_id'],how='left',indicator=True)
    s['added_positive']=s.index.isin(added.loc[added['_merge'].eq('left_only'),'search_id'])
    check('T23_champion_oracle_control',abs(s.champion_oracle.mean()-.524377)<.0000005)
    check('oracle_bounds', (np.maximum(s.champion,s.pctr)+1e-12>=s.champion).all() and (np.maximum(s.champion,s.pctr)+1e-12>=s.pctr).all() and (s.union_oracle+1e-12>=s.champion_oracle).all())
    # Population standard deviations, constant components mapped to zero.
    for col in ('champion','pctr'):
        g=f.groupby('search_id')[col]
        mean=g.transform('mean'); std=g.transform('std',ddof=0)
        f[col+'_z']=np.where(std.eq(0),0,(f[col]-mean)/np.maximum(std,1e-8))
    f['blend']=.9*f.champion_z+.1*f.pctr_z
    check('blend_scores_finite',np.isfinite(f.blend).all())
    _,bs=evaluate(labels,prediction('blend')); s=s.join(bs.ndcg.rename('blend'))
    blendtop=ranked(f,'blend'); blend10=blendtop[blendtop['rank'].le(10)]
    intersect=a10[['search_id','item_id']].merge(blend10[['search_id','item_id']],on=['search_id','item_id']).groupby('search_id').size()
    s['changed_top10']=intersect.reindex(s.index,fill_value=0).ne(np.minimum(10,s.candidate_count))
    s['changed_top1']=~a[a['rank'].eq(1)].set_index('search_id').item_id.eq(blendtop[blendtop['rank'].eq(1)].set_index('search_id').item_id)
    paired=[]; zeros=[]; oracles=[]; blends=[]; segments=[]
    for fold,day in [('T2',2),('T3',3),('T23',None)]:
        q=s if day is None else s[s.day.eq(day)]; n=len(q); diff=q.champion-q.pctr
        imp=diff.gt(1e-12); deg=diff.lt(-1e-12); same=~(imp|deg)
        check(f'{fold}_paired_exhaustive',int(imp.sum()+deg.sum()+same.sum())==n)
        pos=diff.where(imp,0).sum()/n; neg=diff.where(deg,0).sum()/n
        check(f'{fold}_contributions',abs(pos+neg-diff.mean())<1e-12)
        paired.append(dict(fold=fold,searches=n,champion=q.champion.mean(),pctr=q.pctr.mean(),improved_count=imp.sum(),improved_pct=100*imp.mean(),degraded_count=deg.sum(),degraded_pct=100*deg.mean(),unchanged_count=same.sum(),unchanged_pct=100*same.mean(),mean_improvement=diff[imp].mean(),mean_degradation=diff[deg].mean(),positive_contribution=pos,negative_contribution=neg,net_improvement=diff.mean(),top1_agreement_pct=100*q.top1_agreement.mean(),mean_top3_overlap=q.overlap3.mean(),mean_top10_overlap=q.overlap10.mean(),champion_mean_first_positive_rank=q.champion_first_positive_rank.mean(),pctr_mean_first_positive_rank=q.pctr_first_positive_rank.mean()))
        for segment,z in [('all',q),('single_positive',q[q.positive_count.eq(1)]),('multiple_positives',q[q.positive_count.gt(1)])]:
            cp=z.champion.gt(0); pp=z.pctr.gt(0)
            groups={'A':cp&pp,'B':cp&~pp,'C':~cp&pp,'D':~cp&~pp}
            check(f'{fold}_{segment}_zero_partition',sum(int(m.sum()) for m in groups.values())==len(z))
            for group,mask in groups.items():
                sub=z[mask]
                zeros.append(dict(fold=fold,segment=segment,group=group,searches=len(sub),coverage_pct=100*len(sub)/len(z),champion_ndcg=sub.champion.mean(),pctr_ndcg=sub.pctr.mean(),champion_zero_recoverable_pct=100*groups['C'].sum()/(~cp).sum() if (~cp).sum() else np.nan,pctr_zero_corrected_pct=100*groups['B'].sum()/(~pp).sum() if (~pp).sum() else np.nan,both_fail_fraction=groups['D'].mean(),group_c_pctr_contribution=z.pctr.where(groups['C'],0).mean(),group_c_champion_minus_pctr_contribution=(z.champion-z.pctr).where(groups['C'],0).mean()))
            segments.append(dict(fold=fold,segment=segment,searches=len(z),champion=z.champion.mean(),blend=z.blend.mean(),delta=(z.blend-z.champion).mean(),zero_ndcg_rate=100*z.blend.eq(0).mean()))
        oracles.append(dict(fold=fold,champion=q.champion.mean(),pctr=q.pctr.mean(),oracle_switching=np.maximum(q.champion,q.pctr).mean(),switching_delta=(np.maximum(q.champion,q.pctr)-q.champion).mean(),champion_oracle=q.champion_oracle.mean(),union_oracle=q.union_oracle.mean(),union_delta=(q.union_oracle-q.champion_oracle).mean(),mean_union_count=q.union_count.mean(),pctr_adds_positive_pct=100*q.added_positive.mean()))
        idx=f.day.eq(day) if day is not None else np.ones(len(f),dtype=bool)
        comparison,_=compare(labels.loc[idx],prediction('champion').loc[idx],prediction('blend').loc[idx],repetitions=10000,seed=42)
        blends.append(dict(fold=fold,searches=n,champion=comparison['baseline'],blend=comparison['challenger'],delta=comparison['delta'],ci_low=comparison['ci95'][0],ci_high=comparison['ci95'][1],improved=comparison['improved'],degraded=comparison['degraded'],unchanged=comparison['unchanged'],changed_top10_pct=100*q.changed_top10.mean(),changed_top1_pct=100*q.changed_top1.mean(),zero_ndcg_rate=100*q.blend.eq(0).mean()))
    check('input_artifacts_unchanged',before=={str(p):digest(p) for p in INPUTS})
    check('champion_zero_rate_control',abs(s.champion.eq(0).mean()-.3589)<.0001)
    outputs={'paired_error_summary.csv':paired,'zero_ndcg_recovery.csv':zeros,'oracle_complementarity.csv':oracles,'fixed_blend_metrics.csv':blends,'fixed_blend_segments.csv':segments}
    for filename,rows in outputs.items(): pd.DataFrame(rows).to_csv(OUT/filename,index=False)
    runtime=time.monotonic()-start
    (OUT/'validation_checks.json').write_text(json.dumps({'status':'PASS','checks':checks,'runtime_seconds':runtime,'input_sha256':before},indent=2)+'\n')
    lines=['# E01-C Champion vs pCTR','',f'Status: PASS. Runtime: {runtime:.1f} seconds.','', 'Bootstrap: 10,000 search-level repetitions, seed 42, stratified by day; 95% percentile intervals. Oracle results are diagnostic upper bounds, not predictive models.','']
    for filename,rows in outputs.items():
        lines += ['## '+filename,'',pd.DataFrame(rows).to_string(index=False),'']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('OUTPUT',OUT,'RUNTIME',runtime,flush=True)
if __name__=='__main__':
    try: main()
    except Exception as exc:
        (OUT/'validation_checks.json').write_text(json.dumps({'status':'FAIL','checks':checks,'error':repr(exc),'runtime_seconds':time.monotonic()-start},indent=2)+'\n')
        raise
