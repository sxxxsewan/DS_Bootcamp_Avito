import os, time, uuid, datetime
START = time.time()
RUN = os.path.join('experiments_v4', 'runs', 'E06A', datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
os.makedirs(RUN)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS'): os.environ[k] = '1'
for k in ('TMPDIR','TMP','TEMP'): os.environ[k] = os.path.abspath(RUN)
import sys, re, unicodedata, json, resource
from functools import lru_cache
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.abspath('experiments_v4'))
from core.evaluation import align, evaluate, ranking, validate_keys
from core.champion import TOKEN, NUMBER

NAMES = ['numeric_query_coverage','numeric_conflict','structured_token_coverage','compact_query_containment','ordered_bigram_coverage','ordered_subsequence_match','mixed_identifier_coverage','structured_coverage_gain']
DIGITS = re.compile(r'\d+')
SPLIT = re.compile(r'[^\W\d_]+|\d+', re.UNICODE)
HIDDEN = re.compile(r'\[скрыто\]', re.IGNORECASE)

def parse(text):
    text = HIDDEN.sub(' ', unicodedata.normalize('NFKC', text).casefold().replace('ё','е'))
    ordinary = TOKEN.findall(text)
    structured = SPLIT.findall(' '.join(ordinary))
    return ordinary, structured, set(DIGITS.findall(text)), ''.join(ordinary)

@lru_cache(maxsize=100000)
def query_info(q):
    o,s,n,c = parse(q)
    ids = [SPLIT.findall(x) for x in set(o) if any(ch.isalpha() for ch in x) and any(ch.isdigit() for ch in x)]
    return o,s,n,c,ids

def features(q,t):
    qo,qs,qn,qc,ids = query_info(q)
    to,ts,tn,tc = parse(t)
    qset, tset, st = set(qo), set(to), set(ts)
    a = [bool(qn),bool(qn),bool(qs),len(qc)>=4,len(qs)>=2,len(qs)>=2,bool(ids),bool(qo)]
    qb, tb = set(zip(qs,qs[1:])), set(zip(ts,ts[1:]))
    it = iter(ts)
    subseq = all(any(x == y for y in it) for x in qs) if len(qs)>=2 else False
    matched = sum(any(ts[i:i+len(seq)] == seq for i in range(len(ts)-len(seq)+1)) for seq in ids)
    cov = len(set(qs)&st)/len(set(qs)) if qs else 0
    vals = [len(qn&tn)/len(qn) if qn else 0, int(bool(qn and tn and qn.isdisjoint(tn))), cov, int(a[3] and qc in tc), len(qb&tb)/len(qb) if qb else 0, int(subseq), matched/len(ids) if ids else 0, cov-len(qset&tset)/len(qset) if qset else 0]
    cq,ct = q.casefold(),t.casefold()
    return vals, a, len(set(TOKEN.findall(cq)) & set(TOKEN.findall(ct))), len(set(NUMBER.findall(cq)) & set(NUMBER.findall(ct)))

def main():
    chunks=[]
    for chunk in pd.read_csv('data/train.csv',usecols=['search_id','item_id','day','query','title','target'],dtype={'search_id':str,'item_id':str},chunksize=100000):
        chunks.append(chunk.loc[chunk.day.isin([2,3])].copy())
    raw=pd.concat(chunks,ignore_index=True); del chunks
    raw[['query','title']]=raw[['query','title']].fillna('')
    expected={2:(618995,18349,5958,.30270174),3:(628634,18301,5938,.29252218)}
    paths={2:'experiments_v4/runs/E04A/20261213T160923Z-98023db4/T2_B_RAW_oof.csv.gz',3:'experiments_v4/runs/E04B/20261213T162436Z-60561ae2/T3_B_RAW_oof.csv.gz'}
    checks={'warnings':['pandas may emit a deprecation warning for the required float_precision argument; round_trip is explicitly requested.'], 'metrics':{}}
    searchsets=[]; accum=[]
    for day in (2,3):
        df=raw.loc[raw.day.eq(day)].copy().reset_index(drop=True)
        pred=pd.read_csv(paths[day],dtype={'search_id':str,'item_id':str},keep_default_na=False,float_precision='round_trip')
        validate_keys(df); validate_keys(pred)
        aligned=align(df,pred); metrics, per=evaluate(df,pred)
        exp=expected[day]
        assert (metrics['rows'],metrics['search_groups'],metrics['evaluated_groups']) == exp[:3] and abs(metrics['ndcg']-exp[3])<1e-7
        checks['metrics']['T'+str(day)]=metrics
        searchsets.append(set(df.search_id))
        # Align returns labels in raw order, but join explicitly to protect against assumptions.
        df=df.merge(aligned[['search_id','item_id','score']],on=['search_id','item_id'],validate='one_to_one')
        vals=np.empty((len(df),8),dtype=np.float64); apps=np.empty((len(df),8),dtype=bool); controls=np.empty((len(df),2),dtype=np.int32)
        for i,(q,t) in enumerate(zip(df['query'],df.title)):
            vals[i],apps[i],controls[i,0],controls[i,1]=features(q,t)
        assert np.isfinite(vals).all() and (vals[:,:7]>=0).all() and (vals[:,:7]<=1).all() and (np.abs(vals[:,7])<=1+1e-12).all() and (vals[~apps]==0).all()
        for j in range(8): df['v'+str(j)]=vals[:,j]; df['a'+str(j)]=apps[:,j]
        df['c0']=controls[:,0]; df['c1']=controls[:,1]
        df=ranking(df).reset_index(drop=True)
        per=per[['ndcg']]
        for sid,g in df.groupby('search_id',sort=False):
            v=g[['v'+str(j) for j in range(8)]].to_numpy(); a=g[['a'+str(j) for j in range(8)]].to_numpy(bool)
            target=g.target.to_numpy(); ctrl=g[['c0','c1']].to_numpy(); ndcg=per.at[sid,'ndcg']; ev=not pd.isna(ndcg)
            pos=np.flatnonzero(target>0); neg=np.flatnonzero(target[:10]==0)
            # bounded by the number of positive candidates times at most ten
            pi=np.repeat(pos,len(neg)); ni=np.tile(neg,len(pos))
            error=ni<pi; correct=pi<ni
            assert np.all(error | correct) and not np.any(error & correct)
            equal=(ctrl[pi]==ctrl[ni]).all(axis=1)
            row={'day':day,'evaluated':ev,'zero':ev and ndcg==0,'n':len(g)}
            for j in range(8):
                f=v[:,j]; applicable=a[:,j]; delta=(f[pi]-f[ni]) * (-1 if j==1 else 1)
                row['app'+str(j)]=bool(applicable.any()); row['var'+str(j)]=bool(np.ptp(f)>1e-12); row['nonzero'+str(j)]=int(np.count_nonzero(f))
                for pop,mask in [('error',error),('correct',correct)]:
                    for mode,control in [('all',np.ones(len(pi),dtype=bool)),('ctrl',equal)]:
                        m=mask & control & applicable[pi] & applicable[ni]
                        d=delta[m]; fav=int((d>1e-12).sum()); unf=int((d< -1e-12).sum()); tie=int(len(d)-fav-unf)
                        assert fav+unf+tie==len(d)
                        row[f'{j}_{pop}_{mode}']=(len(d),fav,unf,tie)
                if row['zero'] and applicable[-1] and applicable[pos].any():
                    best=(min if j==1 else max)(f[pos[applicable[pos]]]); row['zapp'+str(j)]=1; row['zfav'+str(j)]=int((best < f[min(9,len(f)-1)]-1e-12) if j==1 else (best > f[min(9,len(f)-1)]+1e-12))
                else: row['zapp'+str(j)]=0; row['zfav'+str(j)]=0
            accum.append(row)
        print('Completed',day,metrics,flush=True)
        del df,pred,aligned,vals,apps,controls,per
    assert not searchsets[0]&searchsets[1]
    combined={'rows':sum(checks['metrics'][f'T{x}']['rows'] for x in (2,3)),'search_groups':sum(checks['metrics'][f'T{x}']['search_groups'] for x in (2,3)),'evaluated_groups':sum(checks['metrics'][f'T{x}']['evaluated_groups'] for x in (2,3))}
    combined['ndcg']=sum(checks['metrics'][f'T{x}']['ndcg']*checks['metrics'][f'T{x}']['evaluated_groups'] for x in (2,3))/combined['evaluated_groups']
    assert (combined['rows'],combined['search_groups'],combined['evaluated_groups'])==(1247629,36650,11896) and abs(combined['ndcg']-.29762052)<1e-7
    checks['metrics']['T23']=combined; checks['disjoint_search_ids']=True; checks['all_assertions_passed']=True
    data=pd.DataFrame(accum); coverage=[]; pairs=[]; controlled=[]; zeros=[]
    for period, d in [('T2',data[data.day==2]),('T3',data[data.day==3]),('T23',data)]:
        evaluated=d[d.evaluated]; total_candidates=int(d.n.sum())
        for j,name in enumerate(NAMES):
            n=len(d); e=len(evaluated); av=int(d['app'+str(j)].sum()); var=int(d['var'+str(j)].sum()); evvar=int(evaluated['var'+str(j)].sum())
            coverage.append(dict(period=period,feature=name,search_denominator=n,evaluated_search_denominator=e,candidate_denominator=total_candidates,applicable_searches=av,applicable_search_pct=100*av/n,variation_searches=var,variation_search_pct=100*var/n,evaluated_variation_searches=evvar,evaluated_variation_pct=100*evvar/e,nonzero_candidates=int(d['nonzero'+str(j)].sum()),nonzero_candidate_pct=100*d['nonzero'+str(j)].sum()/total_candidates))
            for pop in ('error','correct'):
                for mode,output in [('all',pairs),('ctrl',controlled)]:
                    arr=np.array(evaluated[f'{j}_{pop}_{mode}'].tolist(),dtype=np.int64); count,fav,unf,tie=arr.T; nt=fav+unf; active=nt>0
                    output.append(dict(period=period,feature=name,population=pop,eligible_pairs=int(count.sum()),eligible_searches=int((count>0).sum()),favorable_pairs=int(fav.sum()),unfavorable_pairs=int(unf.sum()),tied_pairs=int(tie.sum()),non_tied_pairs=int(nt.sum()),non_tied_searches=int(active.sum()),non_tied_pair_fraction=float(nt.sum()/count.sum()) if count.sum() else None,favorable_fraction_non_tied=float(fav.sum()/nt.sum()) if nt.sum() else None,search_macro_favorable=float(np.mean(fav[active]/nt[active])) if active.any() else None))
            za=int(d['zapp'+str(j)].sum()); zf=int(d['zfav'+str(j)].sum()); zeros.append(dict(period=period,feature=name,zero_ndcg_searches=int(d.zero.sum()),applicable_zero_ndcg_searches=za,strictly_favorable_searches=zf,favorable_pct=100*zf/za if za else None))
    for name,rows in [('coverage',coverage),('pair_diagnostics',pairs),('controlled_pair_diagnostics',controlled),('zero_ndcg_opportunities',zeros)]: pd.DataFrame(rows).to_csv(os.path.join(RUN,name+'.csv'),index=False)
    with open(os.path.join(RUN,'validation_checks.json'),'w') as f: json.dump(checks,f,indent=2)
    runtime={'seconds':time.time()-START,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with open(os.path.join(RUN,'runtime.json'),'w') as f: json.dump(runtime,f,indent=2)
    c=pd.DataFrame(coverage).query("period == 'T23'"); p=pd.DataFrame(pairs).query("period == 'T23' and population == 'error'"); co=pd.DataFrame(controlled).query("period == 'T23' and population == 'error'"); z=pd.DataFrame(zeros).query("period == 'T23'")
    table=c[['feature','applicable_search_pct','evaluated_variation_pct']].merge(p[['feature','search_macro_favorable']],on='feature').merge(co[['feature','search_macro_favorable','non_tied_searches']],on='feature',suffixes=('_error','_controlled'))
    with open(os.path.join(RUN,'REPORT.md'),'w') as f:
        f.write('# E06-A structured matching diagnostics\n\nFrozen controls: '+json.dumps(checks['metrics'])+'\n\n## T23 coverage and error-pair comparison\n\n```\n'+table.to_string(index=False)+'\n```\n\n## T23 zero-NDCG oracle opportunities\n\n```\n'+z.to_string(index=False)+'\n```\n\n')
        best=co.dropna(subset=['search_macro_favorable']).sort_values('search_macro_favorable',ascending=False)
        if len(best): f.write('Highest observed controlled error-pair macro preference: '+best.iloc[0]['feature']+' (descriptive, coverage varies).\n\n')
        f.write('Error-only comparisons are conditional on misranking, not unconditional predictive ability. Controlled comparisons are descriptive, not independent or causal incremental value. Zero-NDCG opportunities are oracle comparisons, not achievable recovery rates. Pair counts are not independent significance samples.\n')
    print('RUN',RUN,'RUNTIME',runtime,flush=True)
if __name__=='__main__': main()
