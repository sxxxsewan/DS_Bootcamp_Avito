"""Gate fixed-700 T2 training on a full legacy validation reproduction."""
import os
from pathlib import Path
import sys

V4 = Path(__file__).resolve().parents[1]
ROOT = V4.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(V4))
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
for var in ('TMPDIR', 'TMP', 'TEMP'):
    os.environ[var] = str(V4 / 'cache')

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import resource
import time
import traceback
import unittest
from uuid import uuid4

import catboost
from catboost import CatBoostRanker, Pool
import numpy as np
import pandas as pd

from core.bootstrap import compare
from core.champion import fit_idf, transform
from core.evaluation import KEY, LABELS, align, evaluate, ranking
from core.folds import COMBINATIONS, FOLDS, check_grouping, registry

CONFIG = V4 / 'configs/champion.json'
TRAIN = ROOT / 'data/train.csv'
ID_TYPES = dict.fromkeys(KEY, 'str')
LABEL_TYPES = ID_TYPES | {'day': 'int8', 'target': 'int8'}
ARCHIVE = ROOT / 'experiments_v2/solution_pre_v2.py'
LATER = ROOT / 'experiments_v2/models'


class Blocked(RuntimeError):
    pass


def dump(run, name, value):
    with (run / f'{name}.json').open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def provenance(path):
    with path.open('rb') as f:
        return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                    sha256=hashlib.file_digest(f, 'sha256').hexdigest())


def memory(state, phase, estimate_gib):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            leaf = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
            for level in (leaf, *leaf.parents):
                limit = level / 'memory.max'
                current = level / 'memory.current'
                if limit.is_file() and current.is_file():
                    val = limit.read_text().strip()
                    if val != 'max':
                        available = min(available, max(0, int(val) - int(current.read_text())))
    gib = available / 2**30
    state['memory_checks'].append(dict(phase=phase, available_gib=gib, required_headroom_gib=estimate_gib))
    print(f'{phase}: available RAM {gib:.2f} GiB; required headroom {estimate_gib:.2f} GiB', flush=True)
    if gib < estimate_gib:
        raise Blocked(f'{phase}: {gib:.2f} GiB available below estimated {estimate_gib:.2f} GiB required headroom')


def audit(run, cfg):
    names = None
    manifest = {}
    models = {}
    log = ROOT / 'experiment_results.csv'
    history = pd.read_csv(log)
    training_keys = ('iterations', 'learning_rate', 'depth', 'loss_function', 'random_seed', 'thread_count', 'allow_writing_files')
    for key, name in {'full': 'full'}.__or__(cfg['legacy_folds']).items():
        path = ROOT / 'models' / f'catboost_ranker_{name}.cbm'
        model = CatBoostRanker().load_model(str(path))
        p = model.get_all_params()
        md = dict(model.get_metadata())
        full_params = json.loads(md['params'])
        output = json.loads(md['output_options'])
        training = json.loads(md['training'])['metrics']
        if names is None:
            names = model.feature_names_
        if (len(names) != 55 or model.feature_names_ != names or model.get_cat_feature_indices()
                or model.tree_count_ != 700 or not np.isclose(p['learning_rate'], .05)
                or p['depth'] != 7 or p['random_seed'] != 42 or p['task_type'] != 'CPU'
                or full_params['loss_function'] != {'type': 'YetiRank', 'params': {}}
                or full_params['system_options']['thread_count'] != 4 or output['use_best_model']
                or training['test_metrics_history'] or len(training['learn_metrics_history']) != 700):
            raise ValueError(f'{key}: incompatible Champion metadata')
        if key != 'full' and p != manifest['full']['effective_parameters']:
            raise ValueError(f'{key}: distinct training settings')
        entry = dict(source=provenance(path), model_class=type(model).__name__, tree_count=model.tree_count_,
                     effective_parameters=p, categorical_indices=model.get_cat_feature_indices(),
                     loss_mode='Classic', metadata={k: md[k] for k in ('train_finish_time', 'catboost_version_info', 'model_guid')},
                     metadata_parameters=full_params, output_options=output,
                     learn_iterations=len(training['learn_metrics_history']), eval_iterations=len(training['test_metrics_history']))
        if key != 'full':
            row = history.loc[history.ID.eq('cb_rank_D') & history.validation_scheme.eq(name)]
            if len(row) != 1:
                raise ValueError(f'{key}: missing or ambiguous experiment-results entry')
            row = row.iloc[0]
            logged = json.loads(row.parameters)
            if (Path(row.model_path).name != path.name or row.feature_count != 55
                    or any(logged[k] != cfg['training'][k] for k in training_keys)
                    or logged.get('early_stopping_rounds') is not None or logged.get('use_best_model', False)):
                raise ValueError(f'{key}: incompatible experiment-results entry')
            preds = ROOT / 'validation_predictions' / f'cb_rank_D_{name}.csv.gz'
            entry.update(predictions=provenance(preds), logged_parameters=logged, logged_ndcg=float(row['NDCG@10']))
            models[key] = model
        manifest[key] = entry
    later = {}
    for i in (1, 2, 3):
        path = LATER / f'cb_classic_D_original_fold{i}.cbm'
        m = CatBoostRanker().load_model(str(path))
        other = m.feature_names_
        later[f'T{i+1}'] = dict(source=provenance(path), features=other, tree_count=m.tree_count_,
                                champion_only=[n for n in names if n not in other], later_only=[n for n in other if n not in names])
    dump(run, 'champion_manifest', dict(configuration=cfg, configuration_source=provenance(CONFIG),
                                       experiment_results=provenance(log), original_builder=provenance(ARCHIVE),
                                       later_builder=provenance(ROOT / 'src/solution.py'), models=manifest))
    dump(run, 'champion_features', dict(count=len(names), ordered_features=names, categorical_indices=[], later_models=later))
    return names, models, manifest


def read_labels():
    return pd.read_csv(TRAIN, usecols=LABELS, dtype=LABEL_TYPES, keep_default_na=False)


def read_legacy(entry):
    return pd.read_csv(ROOT / entry['predictions']['path'], dtype=ID_TYPES, keep_default_na=False, float_precision='round_trip')


def raw_chunks(names, *, target=False):
    raw_fields = KEY + names[:16] + ['query', 'title']
    if target:
        raw_fields += ['target']
    # Preserve the original float64 arithmetic; prevent chunk-varying numeric inference.
    types = {x: 'float64' for x in names[:16]} | LABEL_TYPES | {'query': 'str', 'title': 'str'}
    return pd.read_csv(TRAIN, usecols=raw_fields, dtype=types, chunksize=100_000)


def verify_parity(name, names, model, oof, labels, cfg):
    sample_groups = oof.search_id.drop_duplicates().sample(cfg['parity_sample_groups_per_fold'], random_state=42)
    tr_days, va_days = FOLDS[name]
    text, raw = [], []
    for part in raw_chunks(names):
        text.append(part.loc[part.day.isin(tr_days), ['query', 'title']])
        raw.append(part.loc[part.day.isin(va_days) & part.search_id.isin(sample_groups)])
    fitted = fit_idf(pd.concat(text, ignore_index=True))
    del text
    va = pd.concat(raw, ignore_index=True).sort_values('search_id', kind='stable')
    check_grouping(va)
    actual = va[KEY].assign(score=model.predict(transform(va, fitted, names), thread_count=4))
    subset_labels = labels.loc[labels.search_id.isin(sample_groups)]
    paired = align(subset_labels, actual).merge(oof[KEY + ['score']], on=KEY, suffixes=('', '_legacy'), validate='one_to_one')
    diff = (paired.score - paired.score_legacy).abs()
    a = ranking(paired)
    b = ranking(paired.drop(columns='score').rename(columns={'score_legacy': 'score'}))
    matched = a.item_id.to_numpy() == b.item_id.to_numpy()
    groups = int(pd.Series(matched).groupby(a.search_id.to_numpy()).all().sum())
    return dict(rows=len(paired), groups=len(sample_groups), exact_ranking_groups=groups,
                ranking_position_agreement=float(matched.mean()), max_abs_score_difference=float(diff.max()),
                mean_abs_score_difference=float(diff.mean()))


def save_evaluation(run, name, labels, preds):
    metric, groups = evaluate(labels, preds)
    groups.to_csv(run / f'{name}_per_search.csv.gz', mode='x')
    return metric


def write_oof(run, name, oof):
    oof.to_csv(run / f'{name}_oof.csv.gz', index=False, mode='x')


def train_t2(run, state, names, cfg, official_model):
    memory(state, 'T2 load + feature construction', 4.5)
    tr_days, va_days = FOLDS['T2']
    parts = [part.loc[part.day.isin(tr_days + va_days)] for part in raw_chunks(names, target=True)]
    raw = pd.concat(parts, ignore_index=True)
    del parts
    train = raw.loc[raw.day.isin(tr_days)].sort_values('search_id', kind='stable')
    valid = raw.loc[raw.day.isin(va_days)].sort_values('search_id', kind='stable')
    del raw
    check_grouping(train)
    check_grouping(valid)
    smoke_groups = train.search_id.drop_duplicates().sample(24, random_state=42)
    smoke = train.loc[train.search_id.isin(smoke_groups)]
    check_grouping(smoke)
    x = transform(smoke.drop(columns='target'), fit_idf(smoke[['query', 'title']]), names)
    smoke_pool = Pool(x, label=smoke.target, group_id=smoke.search_id, thread_count=4)
    if smoke_pool.get_feature_names() != names or not np.isfinite(official_model.predict(smoke_pool, thread_count=4)).all():
        raise ValueError('T2 complete-group smoke test failed')
    state['smoke'] = {'groups': len(smoke_groups), 'rows': len(smoke), 'feature_count': len(names)}
    del smoke, smoke_pool, x
    fitted = fit_idf(train[['query', 'title']])
    x = transform(train.drop(columns='target'), fitted, names)
    pool = Pool(x, label=train.target, group_id=train.search_id, thread_count=4)
    del x, train
    gc.collect()
    memory(state, 'T2 CatBoost fit', 4.0)
    model = CatBoostRanker(**cfg['training'])
    t0 = time.monotonic()
    print('Training T2: 700 fixed trees, at most 4 CPU threads', flush=True)
    model.fit(pool)
    state['training_seconds'] = time.monotonic() - t0
    del pool
    # Compare like with like: the CBM serializer rounds floating metadata
    # (e.g. 0.05000000074505806 in memory -> 0.05000000075 after load).
    path = run / 'T2_champion.cbm'
    model.save_model(str(path))
    model = CatBoostRanker().load_model(str(path))
    expected, actual = official_model.get_all_params(), model.get_all_params()
    differing = {k: {'expected': expected.get(k), 'actual': actual.get(k)}
                 for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}
    md = model.get_metadata()
    if (model.tree_count_ != 700 or model.feature_names_ != names or model.get_cat_feature_indices() or differing
            or json.loads(md['params'])['system_options']['thread_count'] != 4
            or json.loads(md['training'])['metrics']['test_metrics_history']):
        raise ValueError(f'T2 saved model differs from Champion recipe; parameter differences: {differing}')
    state['t2_model'] = provenance(path)
    state['t2_model']['tree_count'] = model.tree_count_
    state['t2_model']['effective_parameters_match'] = True
    x = transform(valid.drop(columns='target'), fitted, names)
    return valid[LABELS].assign(score=model.predict(x, thread_count=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Reproduce legacy metrics/parity, but do not train T2')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
    run = V4 / 'runs' / 'E00' / run_id
    run.mkdir(parents=True)
    (V4 / 'cache').mkdir(exist_ok=True)
    print(f'Run: {run}', flush=True)
    t0 = time.monotonic()
    state = dict(status='FAIL', run_id=run_id, numpy=np.__version__, pandas=pd.__version__, catboost=catboost.__version__,
                 python=sys.version, python_hash_seed=os.getenv('PYTHONHASHSEED'), training_seconds=0,
                 memory_checks=[], metrics={}, parity={})
    status_path = run / 'run_summary.json'
    try:
        tests = unittest.defaultTestLoader.discover(str(V4 / 'tests'))
        with (run / 'unit_tests.log').open('x') as log:
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(tests)
        state['unit_tests'] = result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
        if not result.wasSuccessful() or result.skipped or not result.testsRun:
            raise ValueError('Unit test gate failed; see unit_tests.log')
        memory(state, 'legacy label and candidate validation', 2.5)
        names, models, manifest = audit(run, cfg)
        state['train_csv'] = provenance(TRAIN)
        labels = read_labels()
        folds = registry(labels)
        for name in FOLDS:
            folds[name]['feature_fit'] = 'IDF on training query/title only; no labels passed to feature adapter'
        dump(run, 'fold_registry', folds)
        metrics = state['metrics']
        oof = {}
        for name in cfg['legacy_folds']:
            va = labels.loc[labels.day.isin(FOLDS[name][1])]
            oof[name] = align(va, read_legacy(manifest[name]))
            metrics[name] = save_evaluation(run, name, va, oof[name])
            write_oof(run, name, oof[name])
        va34 = labels.loc[labels.day.isin(folds['T34']['validation_days'])]
        oof34 = pd.concat([oof['T3'], oof['T4']], ignore_index=True)
        metrics['T34'] = save_evaluation(run, 'T34', va34, oof34)
        for name, actual in metrics.items():
            expected = cfg['reference_ndcg'][name]
            actual['expected_ndcg'] = expected
            actual['difference'] = actual['ndcg'] - expected
        mismatches = {n: m for n, m in metrics.items() if round(m['ndcg'], 6) != m['expected_ndcg']}
        if mismatches or metrics['T34']['evaluated_groups'] != cfg['reference_T34_groups']:
            raise ValueError(f'Legacy NDCG/group gate failed: mismatches={mismatches}; T34={metrics["T34"]}')
        for name in oof:
            if not np.isclose(metrics[name]['ndcg'], manifest[name]['logged_ndcg'], rtol=0, atol=1e-14):
                raise ValueError(f'{name}: legacy metric differs from experiment result')
        self_check, _ = compare(va34, oof34, oof34)
        state['bootstrap_self_comparison'] = self_check
        if self_check['delta'] or self_check['ci95'] != [0, 0] or self_check['improved'] or self_check['degraded']:
            raise ValueError('Bootstrap self-comparison failed')
        del va34, oof34, va
        for name in cfg['legacy_folds']:
            memory(state, f'{name} feature parity', 2.0)
            va = labels.loc[labels.day.isin(FOLDS[name][1])]
            parity = verify_parity(name, names, models[name], oof[name], va, cfg)
            state['parity'][name] = parity
            print(name, metrics[name], parity, flush=True)
        if any(p['max_abs_score_difference'] > cfg['parity_abs_tolerance'] or p['exact_ranking_groups'] != p['groups']
               for p in state['parity'].values()):
            raise ValueError('Saved legacy model/prediction feature parity failed; T2 not trained')
        if args.verify_only:
            state.update(status='BLOCKED', reason='Verification only requested; T2 not trained')
        else:
            del va, labels, oof
            gc.collect()
            oof2 = train_t2(run, state, names, cfg, models['T3'])
            labels = read_labels()
            va2 = labels.loc[labels.day.eq(2)]
            metrics['T2'] = save_evaluation(run, 'T2', va2, oof2)
            write_oof(run, 'T2', oof2)
            for name in ('T23', 'T234'):
                parts = [oof2 if fold == 'T2' else pd.read_csv(run / f'{fold}_oof.csv.gz', dtype=LABEL_TYPES,
                         keep_default_na=False, float_precision='round_trip') for fold in COMBINATIONS[name]]
                truth = labels.loc[labels.day.isin(folds[name]['validation_days'])]
                metrics[name] = save_evaluation(run, name, truth, pd.concat(parts, ignore_index=True))
                del parts, truth
            state['status'] = 'PASS'
    except Blocked as exc:
        state.update(status='BLOCKED', reason=str(exc))
    except KeyboardInterrupt:
        state.update(status='BLOCKED', reason='Execution interrupted')
    except Exception as exc:
        state['reason'] = str(exc)
        traceback.print_exc()
    finally:
        state['execution_seconds'] = time.monotonic() - t0
        state['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        state['artifact_bytes_excluding_summary'] = sum(p.stat().st_size for p in run.iterdir() if p.is_file())
        dump(run, status_path.stem, state)
        print(f"{state['status']} — {status_path}", flush=True)
    return {'PASS': 0, 'FAIL': 1, 'BLOCKED': 2}[state['status']]


if __name__ == '__main__':
    raise SystemExit(main())
