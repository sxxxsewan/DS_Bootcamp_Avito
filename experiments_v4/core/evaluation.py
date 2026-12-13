"""Official linear-gain, macro-averaged search NDCG@10."""
import numpy as np
import pandas as pd

KEY = ['search_id', 'item_id']
LABELS = KEY + ['day', 'target']
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def validate_keys(frame):
    for col in KEY:
        ids = frame[col]
        if (ids.isna().any() or ids.eq('').any()
                or pd.api.types.infer_dtype(ids, skipna=False) not in ('string', 'empty')):
            raise ValueError(f'{col} must contain nonempty string identifiers')
    if frame.duplicated(KEY).any():
        raise ValueError('Duplicate candidate keys')


def align(labels, predictions):
    """Align to complete authoritative labels; never infer completeness from predictions."""
    validate_keys(labels)
    validate_keys(predictions)
    if labels.day.isna().any() or not labels.target.isin([0, 1, 3]).all():
        raise ValueError('Invalid day or target')
    if labels.groupby('search_id', sort=False).day.nunique().gt(1).any():
        raise ValueError('Search spans days')
    if not pd.api.types.is_numeric_dtype(predictions.score) or not np.isfinite(predictions.score.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError('Scores must be finite numbers')
    right = predictions[KEY + ['score'] + [c for c in ('day', 'target') if c in predictions]]
    joined = labels[LABELS].merge(right, on=KEY, how='outer', indicator=True, suffixes=('', '_pred'))
    counts = joined['_merge'].value_counts()
    if counts.get('left_only', 0) or counts.get('right_only', 0):
        raise ValueError(f"Candidate mismatch: missing={counts.get('left_only', 0)}, unexpected={counts.get('right_only', 0)}")
    for c in ('day', 'target'):
        if f'{c}_pred' in joined and not joined[c].eq(joined[f'{c}_pred']).fillna(False).all():
            raise ValueError(f'Prediction {c} mismatch')
    return joined[LABELS + ['score']]


def ranking(frame):
    return frame.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True])


def evaluate(labels, predictions):
    frame = align(labels, predictions)

    def discounted(ordered):
        pos = ordered.groupby('search_id', sort=False).cumcount().to_numpy()
        top = pos < 10
        return (ordered.loc[top, 'target'] * DISCOUNT[pos[top]]).groupby(ordered.loc[top, 'search_id'], sort=False).sum()

    dcg = discounted(ranking(frame))
    ideal = discounted(frame.sort_values(['search_id', 'target'], ascending=[True, False]))
    result = pd.DataFrame({'dcg': dcg, 'idcg': ideal}).join(frame.groupby('search_id').day.first())
    result['ndcg'] = result.dcg / result.idcg.where(result.idcg > 0)
    return {'rows': len(frame), 'search_groups': len(result), 'evaluated_groups': int(result.ndcg.count()),
            'ndcg': float(result.ndcg.mean()) if result.ndcg.count() else None}, result
