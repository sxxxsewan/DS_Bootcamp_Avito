from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def tokens(value: str) -> list[str]:
    return TOKEN_RE.findall(value)


def _idf(documents: pd.Series) -> tuple[dict[str, float], float]:
    unique_documents = pd.unique(documents.map(normalize_text))
    df = Counter()
    count = 0
    for document in unique_documents:
        terms = set(tokens(document))
        if terms:
            count += 1
            df.update(terms)
    unknown = float(np.log(count + 1.0) + 1.0)
    return (
        {term: float(np.log((count + 1.0) / (freq + 1.0)) + 1.0) for term, freq in df.items()},
        unknown,
    )


def add_text_features(
    frame: pd.DataFrame, fit_frame: pd.DataFrame
) -> pd.DataFrame:
    query_idf, query_unknown = _idf(fit_frame["query"].fillna("").astype(str))
    title_idf, title_unknown = _idf(fit_frame["title"].fillna("").astype(str))
    title_lengths = fit_frame["title"].fillna("").astype(str).map(
        lambda value: len(tokens(normalize_text(value)))
    )
    average_title_length = max(float(title_lengths.mean()), 1.0)
    @lru_cache(maxsize=250_000)
    def calculate(query_raw: str, title_raw: str) -> tuple[float, ...]:
        query = normalize_text(query_raw)
        title = normalize_text(title_raw)
        q_tokens, t_tokens = tokens(query), tokens(title)
        q_set, t_set = set(q_tokens), set(t_tokens)

        def grams(value: str, n: int) -> set[str]:
            return {value[i:i + n] for i in range(max(len(value) - n + 1, 0))}

        def jaccard(left: set[str], right: set[str]) -> float:
            union = left | right
            return len(left & right) / len(union) if union else 0.0

        q3, t3 = grams(query, 3), grams(title, 3)
        q4, t4 = grams(query, 4), grams(title, 4)
        q_bigrams = set(zip(q_tokens, q_tokens[1:]))
        t_bigrams = set(zip(t_tokens, t_tokens[1:]))
        common = q_set & t_set

        tf = Counter(t_tokens)
        title_length = len(t_tokens)
        bm25 = 0.0
        for term in q_set:
            frequency = tf[term]
            if not frequency:
                continue
            idf = title_idf.get(term, title_unknown)
            denominator = frequency + 1.2 * (
                1.0 - 0.75 + 0.75 * title_length / average_title_length
            )
            bm25 += idf * frequency * 2.2 / denominator

        positions = [t_tokens.index(term) + 1 for term in common]
        query_position = min(positions) if positions else -1
        title_idf_sum = sum(title_idf.get(term, title_unknown) for term in t_set)
        idf_overlap = sum(query_idf.get(term, query_unknown) for term in common)
        number_match = bool(set(NUMBER_RE.findall(query)) & set(NUMBER_RE.findall(title)))
        return (
            jaccard(q3, t3),
            jaccard(q4, t4),
            bm25,
            jaccard(q_bigrams, t_bigrams),
            float(query_position),
            float(bool(query) and query in title),
            float(len(t_tokens)),
            float(len(q_tokens)),
            title_idf_sum,
            idf_overlap,
            float(number_match),
        )

    columns = (
        "char_3gram_jaccard",
        "char_4gram_jaccard",
        "bm25",
        "bigram_overlap",
        "min_match_pos",
        "query_in_title",
        "title_token_count",
        "query_token_count",
        "title_idf_sum_v2",
        "normalized_idf_overlap",
        "has_common_number_v2",
    )
    values = np.empty((len(frame), len(columns)), dtype=np.float64)
    queries = frame["query"].fillna("").astype(str).to_numpy()
    titles = frame["title"].fillna("").astype(str).to_numpy()
    for i, (query, title) in enumerate(zip(queries, titles)):
        values[i] = calculate(query, title)
    result = frame.copy()
    for i, column in enumerate(columns):
        result[column] = values[:, i]
    return result


def add_group_relative_features(
    frame: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    result = frame.copy()
    grouped = result.groupby("search_id", sort=False)
    for column in columns:
        if column not in result or not pd.api.types.is_numeric_dtype(result[column]):
            continue
        if not grouped[column].nunique(dropna=False).gt(1).any():
            continue
        group_mean = grouped[column].transform("mean")
        group_max = grouped[column].transform("max")
        result[f"{column}_rank_desc"] = grouped[column].rank(
            method="average", ascending=False
        )
        result[f"{column}_percentile"] = grouped[column].rank(
            method="average", pct=True
        )
        result[f"{column}_deviation_mean"] = result[column] - group_mean
        result[f"{column}_deviation_max"] = result[column] - group_max
        if result[column].min(skipna=True) >= 0:
            result[f"{column}_ratio_max"] = result[column] / group_max.replace(0, np.nan)
    return result


def add_duplicate_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    normalized = result["title"].fillna("").map(normalize_text)
    missing = normalized.eq("")
    normalized.loc[missing] = (
        "__missing_title__" + result.loc[missing, "item_id"].astype(str)
    )
    result["_normalized_title_key"] = normalized
    group = result.groupby(["search_id", "_normalized_title_key"], sort=False)
    result["dup_title_count_in_search"] = group["item_id"].transform("size")
    result["price_rank_among_duplicates"] = group["price"].rank(
        method="average", ascending=True
    )
    result["pctr_rank_among_duplicates"] = group["pctr"].rank(
        method="average", ascending=False
    )
    minimum_price = group["price"].transform("min")
    result["is_cheapest_among_duplicates"] = (
        result["price"].eq(minimum_price)
        & result["price"].notna()
        & result["dup_title_count_in_search"].gt(1)
    ).astype("int8")
    return result.drop(columns="_normalized_title_key")
