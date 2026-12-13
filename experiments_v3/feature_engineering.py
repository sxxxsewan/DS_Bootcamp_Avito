from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
TEXT_FEATURES = (
    "char_3gram_jaccard",
    "char_4gram_jaccard",
    "bm25",
    "bigram_overlap",
    "min_match_pos",
    "query_in_title",
    "title_token_count",
    "query_token_count",
    "query_title_idf_overlap",
    "title_idf_sum",
)


def normalize_text(value: object, normalized: bool = True) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    if normalized:
        text = text.casefold()
        text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def _idf(
    documents: pd.Series, normalized: bool
) -> tuple[dict[str, float], float]:
    unique_documents = pd.unique(
        documents.map(lambda value: normalize_text(value, normalized))
    )
    frequencies = Counter()
    document_count = 0
    for document in unique_documents:
        terms = set(_tokens(document))
        if terms:
            frequencies.update(terms)
            document_count += 1
    unknown = float(np.log(document_count + 1.0) + 1.0)
    values = {
        term: float(np.log((document_count + 1.0) / (frequency + 1.0)) + 1.0)
        for term, frequency in frequencies.items()
    }
    return values, unknown


def text_feature_frame(
    query: pd.Series,
    title: pd.Series,
    fit_frame: pd.DataFrame,
    *,
    normalized: bool = True,
    suffix: str = "",
) -> pd.DataFrame:
    if len(query) != len(title):
        raise ValueError("query and title lengths differ")
    query_idf, query_unknown = _idf(
        fit_frame["query"].fillna("").astype(str), normalized
    )
    title_idf, title_unknown = _idf(
        fit_frame["title"].fillna("").astype(str), normalized
    )
    fit_title_tokens = fit_frame["title"].fillna("").astype(str).map(
        lambda value: len(_tokens(normalize_text(value, normalized)))
    )
    average_title_length = max(float(fit_title_tokens.mean()), 1.0)

    @lru_cache(maxsize=500_000)
    def calculate(query_raw: str, title_raw: str) -> tuple[float, ...]:
        query_text = normalize_text(query_raw, normalized)
        title_text = normalize_text(title_raw, normalized)
        query_tokens, title_tokens = _tokens(query_text), _tokens(title_text)
        query_terms, title_terms = set(query_tokens), set(title_tokens)

        def grams(value: str, n: int) -> set[str]:
            return {value[i:i + n] for i in range(max(len(value) - n + 1, 0))}

        def jaccard(left: set, right: set) -> float:
            union = left | right
            return len(left & right) / len(union) if union else 0.0

        query_3, title_3 = grams(query_text, 3), grams(title_text, 3)
        query_4, title_4 = grams(query_text, 4), grams(title_text, 4)
        query_bigrams = set(zip(query_tokens, query_tokens[1:]))
        title_bigrams = set(zip(title_tokens, title_tokens[1:]))
        common_terms = query_terms & title_terms

        term_frequency = Counter(title_tokens)
        title_length = len(title_tokens)
        bm25 = 0.0
        for term in query_terms:
            tf = term_frequency[term]
            if not tf:
                continue
            idf = title_idf.get(term, title_unknown)
            denominator = tf + 1.2 * (
                1.0 - 0.75 + 0.75 * title_length / average_title_length
            )
            bm25 += idf * tf * 2.2 / denominator

        positions = [
            title_tokens.index(term) + 1
            for term in common_terms
        ]
        return (
            jaccard(query_3, title_3),
            jaccard(query_4, title_4),
            bm25,
            jaccard(query_bigrams, title_bigrams),
            float(min(positions)) if positions else -1.0,
            float(bool(query_text) and query_text in title_text),
            float(len(title_tokens)),
            float(len(query_tokens)),
            float(sum(query_idf.get(term, query_unknown) for term in common_terms)),
            float(sum(title_idf.get(term, title_unknown) for term in title_terms)),
        )

    values = np.empty((len(query), len(TEXT_FEATURES)), dtype=np.float32)
    query_values = query.fillna("").astype(str).to_numpy()
    title_values = title.fillna("").astype(str).to_numpy()
    for index, (query_value, title_value) in enumerate(
        zip(query_values, title_values)
    ):
        values[index] = calculate(query_value, title_value)
    names = [name + suffix for name in TEXT_FEATURES]
    return pd.DataFrame(values, columns=names, index=query.index)


def add_group_relative_features(
    frame: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    grouped = frame.groupby("search_id", sort=False)
    added: dict[str, pd.Series] = {}
    for column in columns:
        if column not in frame or not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        varying_groups = grouped[column].nunique(dropna=False).gt(1)
        if not varying_groups.any():
            continue
        group_mean = grouped[column].transform("mean")
        group_max = grouped[column].transform("max")
        added[f"{column}_rank_desc"] = grouped[column].rank(
            method="average", ascending=False
        )
        added[f"{column}_percentile"] = grouped[column].rank(
            method="average", pct=True
        )
        added[f"{column}_deviation_mean"] = frame[column] - group_mean
        added[f"{column}_deviation_max"] = frame[column] - group_max
    if not added:
        return frame.copy()
    return pd.concat([frame, pd.DataFrame(added, index=frame.index)], axis=1)


USER_RECENCY_COLUMNS = (
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
)


def apply_stale_history_proxy(
    frame: pd.DataFrame, delay_hours: int
) -> pd.DataFrame:
    if delay_hours not in {0, 24, 48, 72, 96}:
        raise ValueError("delay_hours must be 0, 24, 48, 72, or 96")
    result = frame.copy()
    for column in USER_RECENCY_COLUMNS:
        if column in result:
            result[column] = result[column] + delay_hours
    item_age = "user_item_hours_since_view"
    if item_age in result:
        result["has_recent_item_view"] = result[item_age].notna().astype("int8")
        result["log1p_item_hours_since_view"] = np.log1p(
            result[item_age].fillna(-1).clip(lower=0)
        )
    logcat_age = "user_logcat_hours_since_view"
    if logcat_age in result:
        result["log1p_logcat_hours_since_view"] = np.log1p(
            result[logcat_age].fillna(-1).clip(lower=0)
        )
    return result
