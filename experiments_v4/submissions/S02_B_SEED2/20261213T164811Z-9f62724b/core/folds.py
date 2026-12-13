"""Expanding temporal partitions and evaluation-only OOF unions."""
from .evaluation import LABELS, validate_keys

FOLDS = {'T2': ((0, 1), (2,)), 'T3': ((0, 1, 2), (3,)), 'T4': ((0, 1, 2, 3), (4,))}
COMBINATIONS = {'T23': ('T2', 'T3'), 'T34': ('T3', 'T4'), 'T234': ('T2', 'T3', 'T4')}


def validate_dataset(labels):
    validate_keys(labels)
    if set(labels.day.unique()) != set(range(5)) or not labels.target.isin([0, 1, 3]).all():
        raise ValueError('Unexpected training day or target values')
    if labels.groupby('search_id', sort=False).day.nunique().ne(1).any():
        raise ValueError('Search spans days')


def summarize(labels):
    return {'rows': len(labels), 'search_groups': int(labels.search_id.nunique()),
            'evaluated_groups': int(labels.loc[labels.target.gt(0), 'search_id'].nunique()),
            'target_distribution': {str(k): int(v) for k, v in labels.target.value_counts().sort_index().items()}}


def registry(labels):
    validate_dataset(labels)
    result = {}
    for name, (train, valid) in FOLDS.items():
        tr = labels.loc[labels.day.isin(train), LABELS]
        va = labels.loc[labels.day.isin(valid), LABELS]
        if max(train) >= min(valid) or tr.search_id.isin(va.search_id).any():
            raise ValueError(f'{name}: temporal leakage')
        result[name] = dict(train_days=train, validation_days=valid, train=summarize(tr),
                            validation=summarize(va), search_overlap=0, duplicate_keys=0,
                            multi_day_searches=0, strictly_forward=True)
    for name, parts in COMBINATIONS.items():
        valid = [d for f in parts for d in FOLDS[f][1]]
        result[name] = dict(components=parts, validation_days=valid,
                            validation=summarize(labels.loc[labels.day.isin(valid)]),
                            duplicate_keys=0, multi_day_searches=0)
    return result


def check_grouping(frame):
    if frame.search_id[frame.search_id.ne(frame.search_id.shift()).fillna(True)].duplicated().any():
        raise ValueError('Noncontiguous search groups')
