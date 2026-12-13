"""Memory-conscious port of the numeric D_all builder in solution_pre_v2.py."""
from collections import Counter
import re

import numpy as np
import pandas as pd

TOKEN = re.compile(r'[^\W_]+')
NUMBER = re.compile(r'\d+(?:[.,]\d+)?')
SPACE = re.compile(r'\s+')
TEXT = ('common_token_count', 'query_token_coverage', 'token_jaccard', 'idf_weighted_token_overlap',
        'common_number_count', 'common_alnum_count', 'exact_normalized_match', 'text_prefix_char_similarity')


def fit_idf(training_text):
    df = Counter()
    count = 0
    for col in ('query', 'title'):
        for text in pd.unique(training_text[col].fillna('')):
            tokens = set(TOKEN.findall(str(text).casefold()))
            if tokens:
                count += 1
                df.update(tokens)
    return {t: float(np.log((count + 1.0) / (n + 1.0)) + 1.0) for t, n in df.items()}, float(np.log(count + 1.0))


def transform(raw, fitted_idf, feature_names):
    """Use complete searches; keep float64 arithmetic until CatBoost's float32 boundary."""
    if 'target' in raw:
        raise ValueError('Pass label-free features')
    idf, unknown = fitted_idf
    cols = {c: raw[c].to_numpy() for c in raw if c not in ('search_id', 'item_id', 'query', 'title')}
    for col in ('price', 'item_age_days'):
        cols[f'log1p_{col}'] = np.log1p(raw[col].clip(lower=0))
    cols['price_missing'] = raw.price.isna()
    cols['item_age_missing'] = raw.item_age_days.isna()
    g = raw.groupby('search_id', sort=False)
    cols['pctr_rank_in_search'] = g.pctr.rank(method='dense', ascending=False)
    cols['pctr_percentile_in_search'] = g.pctr.rank(pct=True, method='average')
    cols['price_rank_in_search'] = g.price.rank(method='dense', ascending=False)
    for col, stat, key in [('price', 'median', 'price_vs_search_median'), ('price', 'mean', 'price_vs_search_mean'),
                           ('item_age_days', 'median', 'item_age_vs_search_median'), ('pctr', 'max', 'pctr_vs_search_max')]:
        cols[key] = raw[col] / g[col].transform(stat).replace(0, np.nan)
    cols['pctr_minus_search_mean'] = raw.pctr - g.pctr.transform('mean')
    cols['search_item_count'] = g.item_id.transform('size')
    cols['search_price_std'] = g.price.transform('std')
    cols['search_pctr_std'] = g.pctr.transform('std')
    for col in raw:
        if col.startswith('user_') or col == 'price_vs_user_logcat_median_7d':
            cols[f'{col}_missing'] = raw[col].isna()
    cols['has_recent_item_view'] = raw.user_item_hours_since_view.notna()
    for tag in ('item', 'logcat'):
        cols[f'log1p_{tag}_hours_since_view'] = np.log1p(raw[f'user_{tag}_hours_since_view'].fillna(-1).clip(lower=0))
    cols['pctr_x_user_views'] = raw.pctr * raw.user_views_7d.fillna(0)
    cols['pctr_x_recent_item'] = raw.pctr * cols['has_recent_item_view']
    cols['price_x_user_preference'] = raw.price * raw.price_vs_user_logcat_median_7d.fillna(0)
    if set(cols) | set(TEXT) != set(feature_names) or len(feature_names) != 55:
        raise ValueError('Champion feature schema mismatch')
    matrix = np.empty((len(raw), len(feature_names)), dtype=np.float32, order='F')
    for i, col in enumerate(feature_names):
        if col in cols:
            matrix[:, i] = cols[col]
    del cols
    indices = [feature_names.index(col) for col in TEXT]
    for i, (query, title) in enumerate(zip(raw['query'].fillna(''), raw['title'].fillna(''))):
        q, t = str(query).casefold(), str(title).casefold()
        qt, tt = set(TOKEN.findall(q)), set(TOKEN.findall(t))
        common = qt & tt
        n = len(common)
        nums = len(set(NUMBER.findall(q)) & set(NUMBER.findall(t)))
        prefix = 0
        for a, b in zip(q, t):
            if a != b:
                break
            prefix += 1
        shorter = min(len(q), len(t))
        matrix[i, indices] = (n, n / len(qt) if qt else 0, n / len(qt | tt) if qt or tt else 0,
                              sum(idf.get(token, unknown) for token in common), nums, n,
                              SPACE.sub(' ', q).strip() == SPACE.sub(' ', t).strip(),
                              prefix / shorter if shorter else 0)
    matrix[np.isinf(matrix)] = np.nan
    return pd.DataFrame(matrix, columns=feature_names, index=raw.index, copy=False)
