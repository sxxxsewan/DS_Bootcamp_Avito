"""E03-A: one controlled T2 learning-rate comparison."""
import os
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import time
import sys

START = time.monotonic()
START_UTC = datetime.now(timezone.utc).isoformat()
V4 = Path(__file__).resolve().parents[1]
ROOT = V4.parent
RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
RUN = V4 / 'runs' / 'E03A' / RUN_ID
RUN.mkdir(parents=True, exist_ok=False)
(RUN / 'tmp').mkdir()
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
for key in ('TMPDIR', 'TMP', 'TEMP'):
    os.environ[key] = str(RUN / 'tmp')
sys.path.insert(0, str(V4))
sys.dont_write_bytecode = True

import gc
import json
import resource
import traceback
import catboost
from catboost import CatBoostRanker, Pool
import numpy as np
import pandas as pd
from core.champion import fit_idf, transform
from core.evaluation import KEY, LABELS, validate_keys, align, evaluate
from core.bootstrap import compare
from core.folds import FOLDS, check_grouping

BASE = V4 / 'runs/E00/20261213T140339Z-3fe235f7'
checks = {}
timing = {'utc_start': START_UTC, 'memory_checks': []}
status = 'FAILED'
reason = ''
trained = 0

def dump(name, value):
    with (RUN / name).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def check(name, condition, expected, actual):
    checks[name] = {'status': 'PASS' if condition else 'FAIL', 'expected': expected, 'actual': actual}
    if not condition:
        raise ValueError(f'{name}: expected {expected}, actual {actual}')

def memory(phase, required):
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            for level in (leaf, *leaf.parents):
                limit, current = level / 'memory.max', level / 'memory.current'
                if limit.is_file() and current.is_file():
                    val = limit.read_text().strip()
                    if val != 'max':
                        available = min(available, max(0, int(val) - int(current.read_text())))
    gib = available / 2**30
    timing['memory_checks'].append({'phase': phase, 'available_gib': gib, 'required_gib': required})
    print(phase, gib, 'GiB available', flush=True)
    if gib < required:
        raise MemoryError(f'{phase}: {gib:.3f} GiB available, {required} GiB required')

def main():
    global trained, status
    cfg = json.loads((V4 / 'configs/champion.json').read_text())['training']
    expected = dict(iterations=700, learning_rate=0.05, depth=7, loss_function='YetiRank', random_seed=42, task_type='CPU', thread_count=4, allow_writing_files=False, use_best_model=False, verbose=False)
    check('constructor', cfg == expected, expected, cfg)
    new = dict(cfg, learning_rate=0.07)
    diff = {k: [cfg.get(k), new.get(k)] for k in cfg.keys() | new.keys() if cfg.get(k) != new.get(k)}
    check('constructor_diff', list(diff) == ['learning_rate'], ['learning_rate'], list(diff))
    dump('training_config.json', {'champion': cfg, 'Y07': new, 'differences': diff})
    frozen = CatBoostRanker().load_model(str(BASE / 'T2_champion.cbm'))
    names = frozen.feature_names_
    check('frozen_schema', len(names) == len(set(names)) == 55 and not frozen.get_cat_feature_indices() and frozen.tree_count_ == 700, '55 unique numeric features and 700 trees', {'features': len(names), 'unique': len(set(names)), 'categorical': len(frozen.get_cat_feature_indices()), 'trees': frozen.tree_count_})
    check('fold', FOLDS['T2'] == ((0, 1), (2,)), [[0, 1], [2]], FOLDS['T2'])
    memory('before feature construction', 4.5)
    t = time.monotonic()
    projection = KEY + names[:16] + ['query', 'title', 'target']
    types = {x: 'float64' for x in names[:16]} | dict.fromkeys(KEY, 'str') | {'day': 'int8', 'target': 'int8', 'query': 'str', 'title': 'str'}
    parts = [part.loc[part.day.isin((0, 1, 2))] for part in pd.read_csv(ROOT / 'data/train.csv', usecols=projection, dtype=types, chunksize=100000)]
    raw = pd.concat(parts, ignore_index=True)
    del parts
    train = raw.loc[raw.day.isin((0, 1))].sort_values('search_id', kind='stable')
    valid = raw.loc[raw.day.eq(2)].sort_values('search_id', kind='stable')
    del raw
    for name, frame, rows, groups, days in [('train', train, 1346832, 39306, [0, 1]), ('validation', valid, 618995, 18349, [2])]:
        validate_keys(frame); check_grouping(frame)
        actual = [len(frame), int(frame.search_id.nunique()), sorted(map(int, frame.day.unique()))]
        check(name + '_dimensions_days', actual == [rows, groups, days], [rows, groups, days], actual)
        check(name + '_targets_and_day_groups', bool(frame.target.isin([0, 1, 3]).all() and frame.groupby('search_id', sort=False).day.nunique().eq(1).all()), True, bool(frame.target.isin([0, 1, 3]).all() and frame.groupby('search_id', sort=False).day.nunique().eq(1).all()))
    check('temporal_isolation', not train.search_id.isin(valid.search_id).any() and train.day.max() < valid.day.min(), True, not train.search_id.isin(valid.search_id).any() and bool(train.day.max() < valid.day.min()))
    labels = valid[LABELS].copy()
    timing['raw_loading_seconds'] = time.monotonic() - t
    baseline = pd.read_csv(BASE / 'T2_oof.csv.gz', dtype=dict.fromkeys(KEY, 'str'), keep_default_na=False, float_precision='round_trip')
    check('baseline_schema', list(baseline.columns) == LABELS + ['score'], LABELS + ['score'], list(baseline.columns))
    baseline = align(labels, baseline)
    bm, bg = evaluate(labels, baseline)
    check('baseline_metric', round(bm['ndcg'], 6) == 0.301110 and bm['evaluated_groups'] == 5958, {'rounded_ndcg': 0.301110, 'evaluated': 5958}, {'rounded_ndcg': round(bm['ndcg'], 6), 'evaluated': bm['evaluated_groups']})
    t = time.monotonic()
    fitted = fit_idf(train[['query', 'title']])
    x = transform(valid.drop(columns='target'), fitted, names)
    check('validation_feature_schema', list(x.columns) == names, names, list(x.columns))
    timing['feature_construction_seconds'] = time.monotonic() - t
    t = time.monotonic()
    reproduced = align(labels, valid[KEY].assign(score=frozen.predict(x, thread_count=4)))
    differences = np.abs(reproduced.score.to_numpy() - baseline.score.to_numpy())
    parity = {'rows': len(differences), 'exact_equal': int((differences == 0).sum()), 'max_abs_difference': float(differences.max()), 'mean_abs_difference': float(differences.mean()), 'above_1e-10': int((differences > 1e-10).sum())}
    check('full_prediction_parity', parity['rows'] == 618995 and parity['above_1e-10'] == 0, '618995 rows; zero differences above 1e-10', parity)
    timing['frozen_parity_seconds'] = time.monotonic() - t
    del x, reproduced, differences
    gc.collect()
    t = time.monotonic()
    x = transform(train.drop(columns='target'), fitted, names)
    pool = Pool(x, label=train.target, group_id=train.search_id, thread_count=4)
    check('pool_schema', pool.get_feature_names() == names, names, pool.get_feature_names())
    del x, train
    gc.collect()
    timing['feature_construction_seconds'] += time.monotonic() - t
    memory('before training', 4.0)
    model = CatBoostRanker(**new)
    t = time.monotonic()
    print('Starting the single permitted model fit', flush=True)
    trained = 1
    model.fit(pool)
    timing['training_seconds'] = time.monotonic() - t
    model.save_model(str(RUN / 'Y07.cbm'))
    del model, pool
    gc.collect()
    model = CatBoostRanker().load_model(str(RUN / 'Y07.cbm'))
    a, b = frozen.get_all_params(), model.get_all_params()
    differences = {k: {'champion': a.get(k, '<missing>'), 'Y07': b.get(k, '<missing>')} for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]}
    metadata = {label: json.loads(m.get_metadata()['params']) for label, m in [('champion', frozen), ('Y07', model)]}
    histories = {label: json.loads(m.get_metadata()['training'])['metrics']['test_metrics_history'] for label, m in [('champion', frozen), ('Y07', model)]}
    audit = {'champion': a, 'Y07': b, 'differences': differences, 'feature_names': names, 'thread_counts': {k: v['system_options']['thread_count'] for k, v in metadata.items()}, 'test_histories': histories, 'tree_counts': [frozen.tree_count_, model.tree_count_]}
    dump('effective_parameters.json', audit)
    check('effective_parameters', set(differences) == {'learning_rate'} and np.isclose(a['learning_rate'], .05, atol=1e-8, rtol=0) and np.isclose(b['learning_rate'], .07, atol=1e-8, rtol=0) and a['l2_leaf_reg'] == b['l2_leaf_reg'] and np.isclose(a['l2_leaf_reg'], 1e-20, rtol=1e-6, atol=0) and a['iterations'] == b['iterations'] == 700 and a['depth'] == b['depth'] == 7 and a['random_seed'] == b['random_seed'] == 42 and model.tree_count_ == 700 and model.feature_names_ == names and not model.get_cat_feature_indices() and all(v == 4 for v in audit['thread_counts'].values()) and not any(histories.values()), 'only learning_rate differs; frozen L2, schema, metadata and 700 trees', {'differences': differences, 'L2': [a.get('l2_leaf_reg'), b.get('l2_leaf_reg')], 'threads': audit['thread_counts'], 'trees': audit['tree_counts']})
    t = time.monotonic()
    x = transform(valid.drop(columns='target'), fitted, names)
    generated = labels.assign(score=model.predict(x, thread_count=4))
    generated.to_csv(RUN / 'T2_Y07_oof.csv.gz', index=False, mode='x', compression='gzip')
    saved = pd.read_csv(RUN / 'T2_Y07_oof.csv.gz', dtype=dict.fromkeys(KEY, 'str'), keep_default_na=False, float_precision='round_trip')
    check('oof_schema', list(saved.columns) == LABELS + ['score'], LABELS + ['score'], list(saved.columns))
    saved = align(labels, saved)
    check('oof_round_trip', np.array_equal(saved.score.to_numpy(), generated.score.to_numpy()), 'exact score equality', bool(np.array_equal(saved.score.to_numpy(), generated.score.to_numpy())))
    timing['prediction_seconds'] = time.monotonic() - t
    del x, valid, generated
    gc.collect()
    t = time.monotonic()
    ym, yg = evaluate(labels, saved)
    check('evaluation_population', ym['evaluated_groups'] == 5958 and bg.dropna(subset=['ndcg']).index.equals(yg.dropna(subset=['ndcg']).index), '5958 matching searches', ym['evaluated_groups'])
    metrics = {'champion': bm, 'Y07': ym, 'delta': ym['ndcg'] - bm['ndcg']}
    dump('metrics.json', metrics)
    summary, paired = compare(labels, baseline, saved, repetitions=10000, seed=42, batch=32)
    check('bootstrap_consistency', len(paired) == 5958 and paired.index.is_unique and paired.day.eq(2).all() and summary['improved'] + summary['degraded'] + summary['unchanged'] == 5958 and np.isclose(summary['delta'], metrics['delta'], atol=1e-14, rtol=0) and summary['by_day']['2']['ci95'] == summary['ci95'] and np.isclose(summary['by_day']['2']['delta'], summary['delta'], atol=1e-14, rtol=0), 'paired population and day summary consistent', {'groups': len(paired), 'delta': summary['delta']})
    dump('paired_bootstrap.json', summary)
    positive = labels.target.gt(0).groupby(labels.search_id).sum()
    paired['positive_count'] = positive.reindex(paired.index)
    paired['segment'] = np.where(paired.positive_count == 1, 'SINGLE_POSITIVE', 'MULTIPLE_POSITIVE')
    check('segment_population', bool(paired.positive_count.ge(1).all()), 'all evaluated searches positive', bool(paired.positive_count.ge(1).all()))
    segments = []
    for name in ['SINGLE_POSITIVE', 'MULTIPLE_POSITIVE']:
        p = paired.loc[paired.segment.eq(name)]
        segments.append(dict(segment=name, searches=len(p), share=len(p)/len(paired), champion=float(p.baseline.mean()), Y07=float(p.challenger.mean()), delta=float(p.delta.mean()), improved=int(p.delta.gt(0).sum()), degraded=int(p.delta.lt(0).sum()), unchanged=int(p.delta.eq(0).sum()), contribution=float(p.delta.sum()/len(paired))))
    check('segment_reconstruction', sum(s['searches'] for s in segments) == 5958 and np.isclose(sum(s['contribution'] for s in segments), metrics['delta'], atol=1e-14, rtol=0) and all(np.isclose(sum(s['share'] * s[k] for s in segments), v, atol=1e-14, rtol=0) for k, v in [('champion', bm['ndcg']), ('Y07', ym['ndcg'])]), 'segments reconstruct metrics and delta', segments)
    paired.rename_axis('search_id').reset_index().to_csv(RUN / 'paired_searches.csv.gz', index=False, mode='x', compression='gzip')
    pd.DataFrame(segments).to_csv(RUN / 'segments.csv', index=False, mode='x')
    timing['evaluation_diagnostics_seconds'] = time.monotonic() - t
    dump('validation_checks.json', checks)
    status = 'PASS'
    report = f'''# E03-A — controlled YetiRank learning rate test\n\n## A. Identity and objective\nY07 changes only the Champion learning rate from 0.05 to 0.07.\n\n## B. Frozen baseline provenance\n{BASE / 'T2_champion.cbm'} and {BASE / 'T2_oof.csv.gz'}\n\n## C. Temporal split and dimensions\nTraining days 0–1: 1,346,832 candidates, 39,306 searches. Validation day 2: 618,995 candidates, 18,349 searches; 5,958 evaluated.\n\n## D. Controlled change\nConstructor difference: {diff}\n\n## E. Feature pipeline and full frozen parity\nTraining-only IDF; 55 ordered features. Parity: {parity}\n\n## F. Effective model parameter audit\nEffective parameters and metadata: see effective_parameters.json. Differences: {differences}. L2: {a['l2_leaf_reg']:.12e} / {b['l2_leaf_reg']:.12e}; trees 700 / 700; threads 4 / 4; categorical features 0 / 0; use_best_model false.\n\n## G. Main results\nChampion {bm['ndcg']:.10f}; Y07 {ym['ndcg']:.10f}; signed delta {metrics['delta']:+.10f}.\n\n## H. Paired bootstrap\n{summary}\n\n## I. Segment diagnostics\n{pd.DataFrame(segments).to_markdown(index=False)}\n\n## J. Validation checks\nAll checks passed; see validation_checks.json.\n\n## K. Runtime and peak memory\nSee runtime.json.\n\n## L. Interpretation and limitations\nThis is a development screening result, not proof of temporal generalization. A confidence interval containing zero does not establish equivalence; one excluding zero is nominal evidence for this comparison, not a guarantee of leaderboard improvement. No leaderboard extrapolation or ensemble claim is made; Y07 is not the official Champion.\n\n## M. Artifact inventory\nSee manifest.json.\n'''
    (RUN / 'REPORT.md').write_text(report)
    return projection

projection = None
try:
    projection = main()
except MemoryError as exc:
    status, reason = 'BLOCKED', str(exc)
    traceback.print_exc()
except Exception as exc:
    status, reason = ('INVALID' if trained and 'effective_parameters' in checks and checks['effective_parameters']['status'] == 'FAIL' else 'FAILED'), str(exc)
    traceback.print_exc()
finally:
    timing.update(utc_finish=datetime.now(timezone.utc).isoformat(), total_seconds=time.monotonic()-START, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if not (RUN / 'validation_checks.json').exists(): dump('validation_checks.json', checks)
    dump('runtime.json', timing)
    inventory = sorted(p.name for p in RUN.iterdir() if p.is_file()) + ['manifest.json']
    dump('manifest.json', {'experiment': 'E03A', 'run_id': RUN_ID, 'status': status, 'reason': reason, 'new_model_fits_started': trained, 'runner': str(Path(__file__).resolve()), 'baseline_model': str(BASE / 'T2_champion.cbm'), 'baseline_oof': str(BASE / 'T2_oof.csv.gz'), 'raw_data': str(ROOT / 'data/train.csv'), 'permitted_projection': projection, 'fold': FOLDS['T2'], 'python': sys.version, 'catboost': catboost.__version__, 'pandas': pd.__version__, 'numpy': np.__version__, 'threads': {k: os.environ[k] for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}, 'seed': 42, 'bootstrap': {'repetitions': 10000, 'seed': 42, 'batch': 32}, 'artifacts': inventory})
    if status != 'PASS':
        (RUN / 'REPORT.md').write_text(f'# E03-A: {status}\n\nReason: {reason}\n\nFits started: {trained}. See validation_checks.json and runtime.json for available diagnostics.\n')
    print(f'{status}: {reason} Run: {RUN}', flush=True)
