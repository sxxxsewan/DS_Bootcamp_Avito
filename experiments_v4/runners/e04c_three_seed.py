"""E04-C pre-training audit; training is deliberately disabled pending implementation."""
import os, sys, json, time, resource, traceback
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

START = time.monotonic()
V4 = Path(__file__).resolve().parents[1]
ROOT = V4.parent
RUN = V4 / 'runs' / 'E04C' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
(RUN / 'tmp').mkdir()
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
for key in ('TMPDIR', 'TMP', 'TEMP'):
    os.environ[key] = str(RUN / 'tmp')
sys.dont_write_bytecode = True
import numpy as np
import catboost
from catboost import CatBoostRanker

FILES = {
    'T2_Y42': V4 / 'runs/E00/20261213T140339Z-3fe235f7/T2_champion.cbm',
    'T3_Y42': ROOT / 'models/catboost_ranker_temporal_fold_1.cbm',
    'T2_Y2026': V4 / 'runs/E04A/20261213T160923Z-98023db4/Y2026.cbm',
    'T3_Y2026': V4 / 'runs/E04B/20261213T162436Z-60561ae2/T3_Y2026.cbm',
}
audit, checks = {}, {}
def dump(name, obj):
    with (RUN / name).open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)
        f.write('\n')

def check(name, value):
    checks[name] = bool(value)
    if not value:
        raise ValueError('Failed audit: ' + name)

status = 'INCOMPLETE'
reason = 'Training and evaluation pipeline not implemented; stopped before fitting.'
try:
    names = None
    for key, path in FILES.items():
        m = CatBoostRanker().load_model(str(path))
        p = m.get_all_params()
        md = dict(m.get_metadata())
        params = json.loads(md['params'])
        output = json.loads(md['output_options'])
        history = json.loads(md['training'])['metrics']
        features = m.feature_names_
        audit[key] = {'path': str(path), 'class': type(m).__name__, 'tree_count': m.tree_count_,
                      'effective_parameters': p, 'feature_names': features,
                      'categorical_indices': m.get_cat_feature_indices(), 'metadata_parameters': params,
                      'output_options': output, 'learn_history_count': len(history['learn_metrics_history']),
                      'test_history_count': len(history['test_metrics_history'])}
        dump('frozen_model_audit.json', audit)
        check(key + '_class', isinstance(m, CatBoostRanker))
        check(key + '_trees', m.tree_count_ == 700 and p['iterations'] == 700)
        check(key + '_depth', p['depth'] == 7)
        check(key + '_learning_rate', np.isclose(p['learning_rate'], .05, rtol=1e-6, atol=0))
        check(key + '_loss', params['loss_function'] == {'type': 'YetiRank', 'params': {}})
        check(key + '_l2', np.isclose(p['l2_leaf_reg'], 1e-20, rtol=1e-6, atol=0))
        check(key + '_seed', p['random_seed'] == (2026 if key.endswith('2026') else 42))
        check(key + '_cpu', p['task_type'] == 'CPU')
        check(key + '_threads', params['system_options']['thread_count'] == 4)
        check(key + '_features', len(features) == len(set(features)) == 55 and not m.get_cat_feature_indices())
        check(key + '_history', not history['test_metrics_history'] and not output['use_best_model'])
        if names is None:
            names = features
        check(key + '_schema', names == features)
    for fold in ('T2', 'T3'):
        a, b = audit[fold + '_Y42']['effective_parameters'], audit[fold + '_Y2026']['effective_parameters']
        diffs = {k: [a.get(k), b.get(k)] for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]}
        audit[fold + '_effective_differences'] = diffs
        check(fold + '_differences', diffs == {'random_seed': [42, 2026]})
    dump('frozen_model_audit.json', audit)
except Exception as exc:
    reason = 'Audit failed: ' + str(exc)
    traceback.print_exc()
finally:
    dump('validation_checks.json', checks)
    dump('runtime.json', {'total_seconds': time.monotonic() - START, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    dump('manifest.json', {'status': status, 'reason': reason, 'new_model_fits': {'T2': 0, 'T3': 0}, 'inputs': {k: str(v) for k, v in FILES.items()}, 'catboost': catboost.__version__})
    (RUN / 'REPORT.md').write_text('# E04-C incomplete\n\n' + reason + '\n\nNo training was performed. No metrics were computed.\n')
    print(status, reason, RUN, flush=True)
