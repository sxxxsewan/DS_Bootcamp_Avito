#!/usr/bin/env python3
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

start = time.perf_counter()
root = Path('experiments_v4')
source = root / 'runs/E00/20261213T140339Z-3fe235f7'
out = root / 'runs/E01B' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8])
out.mkdir(parents=True, exist_ok=False)
ks = [1, 3, 5, 10, 15, 20, 30, 'ALL']
discount = 1 / np.log2(np.arange(2, 12))
checks = {}
def check(name, condition, detail=None):
    checks[name] = {'pass': bool(condition), 'detail': detail}
    if not condition:
        (out / 'validation_checks.json').write_text(json.dumps(checks, indent=2))
        raise RuntimeError(f'Validation failed: {name}: {detail}')

records, sizes, candidates = [], {}, {}
for fold in ['T2', 'T3']:
    path = source / f'{fold}_oof.csv.gz'
    if not path.is_file():
        raise FileNotFoundError(f'Required artifact missing: {path}')
    df = pd.read_csv(path, dtype={'search_id': str, 'item_id': str})
    candidates[fold] = len(df)
    check(f'{fold}_input_valid', df[['search_id', 'item_id', 'target', 'score']].notna().all().all() and df.target.isin([0, 1, 3]).all(), f'{len(df)} candidates')
    df.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True], kind='stable', inplace=True)
    sizes[fold] = df.groupby('search_id', sort=False).size().to_numpy()
    for _, group in df.groupby('search_id', sort=False):
        y = group.target.to_numpy(dtype=float)
        ideal = np.sort(y)[::-1][:10]
        idcg = ideal @ discount[:len(ideal)]
        if not idcg:
            continue
        top = y[:10]
        champion = top @ discount[:len(top)] / idcg
        records.append({'fold': fold, 'y': y, 'idcg': idcg, 'champion': champion})
    del df

expected = {'T2': (618995, 5958, 0.301110), 'T3': (628634, 5938, 0.290715), 'T23': (1247629, 11896, 0.295921)}
for fold in ['T2', 'T3', 'T23']:
    rows = [r for r in records if fold == 'T23' or r['fold'] == fold]
    n = sum(candidates.values()) if fold == 'T23' else candidates[fold]
    actual = (n, len(rows), round(float(np.mean([r['champion'] for r in rows])), 6))
    check(f'{fold}_controls', actual == expected[fold], {'actual': actual, 'expected': expected[fold]})

for r in records:
    y, idcg = r['y'], r['idcg']
    r['positives'] = int((y > 0).sum())
    for k in ks:
        n = len(y) if k == 'ALL' else min(k, len(y))
        reordered = np.concatenate((np.sort(y[:n])[::-1], y[n:]))[:10]
        r[f'o{k}'] = reordered @ discount[:len(reordered)] / idcg
        r[f'p{k}'] = int((y[:n] > 0).sum())
        r[f'm{k}'] = float(y[:n].sum() / idcg)
    r['mass'] = float(y.sum() / idcg)

p = pd.DataFrame([{k: v for k, v in r.items() if k != 'y'} for r in records])
o = p[[f'o{k}' for k in ks]].to_numpy()
c = p.champion.to_numpy()
tol = 1e-10
check('oracle_1_equals_champion_per_search', np.allclose(o[:, 0], c, atol=tol, rtol=0))
check('oracle_all_equals_one_per_search', np.allclose(o[:, -1], 1, atol=tol, rtol=0))
check('oracle_monotonic_per_search', np.all(np.diff(o, axis=1) >= -tol))
check('oracle_not_below_champion_per_search', np.all(o >= c[:, None] - tol))
check('loss_decomposition_per_search', np.allclose((p.o10 - p.champion) + (1 - p.o10), 1 - p.champion, atol=tol, rtol=0))
check('increments_sum_to_loss_per_search', np.allclose((o[:, 1] - c) + np.diff(o[:, 1:], axis=1).sum(axis=1), 1 - c, atol=tol, rtol=0))
check('T23_segment_counts', ((p.positives == 1).sum(), (p.positives >= 2).sum()) == (6371, 5525), {'single': int((p.positives == 1).sum()), 'multiple': int((p.positives >= 2).sum())})
previous = pd.read_csv(root / 'runs/E01/partial/positive_rank_distribution.csv')
for k, buckets in [(10, ['1', '2-3', '4-5', '6-10']), (20, ['1', '2-3', '4-5', '6-10', '11-15', '16-20'])]:
    prior = previous[(previous.fold == 'T23') & (previous.target == 'all') & previous.bucket.isin(buckets)].mass_share.sum()
    actual = p[f'm{k}'].sum() / p.mass.sum()
    check(f'T23_mass_coverage_{k}', abs(actual - prior) < 1e-8 and abs(actual - {10: .4850, 20: .7506}[k]) < .0001, {'actual': actual, 'previous': prior})

oracle, losses, increments, segments = [], [], [], []
for fold in ['T2', 'T3', 'T23']:
    x = p if fold == 'T23' else p[p.fold == fold]
    sz = np.concatenate(list(sizes.values())) if fold == 'T23' else sizes[fold]
    base = x.champion.mean()
    total = 1 - base
    for k in ks:
        value = x[f'o{k}'].mean()
        oracle.append({'fold': fold, 'K': k, 'oracle_ndcg': value, 'delta': value-base, 'recovered_headroom_pct': 100*(value-base)/total, 'positive_recall_pct': 100*x[f'p{k}'].sum()/x.positives.sum(), 'normalized_mass_coverage_pct': 100*x[f'm{k}'].sum()/x.mass.sum(), 'searches_with_positive_pct': 100*(x[f'p{k}']>0).mean(), 'scoring_fraction_pct': 100*(sz.sum() if k == 'ALL' else np.minimum(sz,k).sum())/sz.sum()})
    ordering = (x.o10 - x.champion).mean()
    selection = (1 - x.o10).mean()
    losses.append({'fold': fold, 'champion_ndcg': base, 'total_loss': total, 'ordering_loss': ordering, 'selection_loss': selection, 'ordering_share_pct': 100*ordering/total, 'selection_share_pct': 100*selection/total})
    prev, label = x.champion, 'Champion'
    for k in [3, 5, 10, 15, 20, 30, 'ALL']:
        delta = (x[f'o{k}'] - prev).mean()
        increments.append({'fold': fold, 'rank_interval': f'{label} → {k}', 'absolute_ndcg': delta, 'total_loss_pct': 100*delta/total})
        prev, label = x[f'o{k}'], str(k)
    for name, seg in [('single', x[x.positives == 1]), ('multiple', x[x.positives >= 2])]:
        segments.append({'fold': fold, 'segment': name, 'searches': len(seg), 'share_pct': 100*len(seg)/len(x), 'champion_ndcg': seg.champion.mean(), **{f'oracle_{k}': seg[f'o{k}'].mean() for k in [10,15,20,30]}, 'ordering_loss': (seg.o10-seg.champion).mean(), 'selection_loss': (1-seg.o10).mean(), 'zero_ndcg_pct': 100*np.isclose(seg.champion, 0, atol=tol, rtol=0).mean(), 'perfect_ndcg_pct': 100*np.isclose(seg.champion, 1, atol=tol, rtol=0).mean()})
check('combined_search_weighting', abs(losses[2]['champion_ndcg'] - sum(losses[i]['champion_ndcg'] * len(p[p.fold == f]) for i, f in enumerate(['T2','T3'])) / len(p)) < tol)
checks['T23_top10_positive_diagnostics'] = {'pass': True, 'detail': {'no_positive_pct': 100*float((p.p10 == 0).mean()), 'all_positives_pct': 100*float((p.p10 == p.positives).mean())}}
for name, data in [('oracle_metrics',oracle), ('loss_decomposition',losses), ('incremental_headroom',increments), ('positive_count_segments',segments)]:
    pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)
checks['runtime_seconds'] = time.perf_counter() - start
(out / 'validation_checks.json').write_text(json.dumps(checks, indent=2))
report = ['# E01-B Champion oracle diagnostic', '', 'Oracle results are theoretical upper bounds, not achievable-performance predictions.', 'NDCG and positive coverage use evaluated searches; scoring fractions use all searches.', '']
for title, data in [('Oracle metrics', oracle), ('Loss decomposition', losses), ('Incremental headroom', increments), ('Positive-count segments', segments)]:
    report += [f'## {title}', '', pd.DataFrame(data).to_string(index=False), '']
report += ['## Validation and diagnostics', '', '```json', json.dumps(checks, indent=2), '```', '']
(out / 'REPORT.md').write_text('\n'.join(report))
print(f'PASS {out} runtime_seconds={time.perf_counter()-start:.2f}')
