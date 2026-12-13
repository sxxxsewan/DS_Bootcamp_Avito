from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, CatBoostRanker
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupShuffleSplit


SEED = 42
K = 10
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "experiments_v2" / "models"
PRED_DIR = ROOT / "experiments_v2" / "validation_predictions"
TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def ndcg_per_group(
    frame: pd.DataFrame, scores: np.ndarray, k: int = K
) -> pd.Series:
    if len(frame) != len(scores):
        raise ValueError("scores length must match validation rows")
    frame = frame[["search_id", "item_id", "target"]].copy()
    frame["item_id"] = frame["item_id"].astype("string")
    ranked = pd.DataFrame(
        {
            "search_id": frame["search_id"].to_numpy(),
            "item_id": frame["item_id"].to_numpy(),
            "target": frame["target"].to_numpy(),
            "_score": np.asarray(scores),
        }
    ).sort_values(
        ["search_id", "_score", "item_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    ranked["_rank"] = ranked.groupby("search_id", sort=False).cumcount()
    ranked = ranked.loc[ranked["_rank"] < k]
    ranked["_gain"] = ranked["target"] / np.log2(ranked["_rank"] + 2)
    dcg = ranked.groupby("search_id", sort=False)["_gain"].sum()

    ideal = frame.copy()
    ideal["item_id"] = ideal["item_id"].astype("string")
    ideal = ideal.sort_values(
        ["search_id", "target", "item_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    ideal["_rank"] = ideal.groupby("search_id", sort=False).cumcount()
    ideal = ideal.loc[ideal["_rank"] < k]
    ideal["_gain"] = ideal["target"] / np.log2(ideal["_rank"] + 2)
    idcg = ideal.groupby("search_id", sort=False)["_gain"].sum()

    result = pd.concat([dcg.rename("dcg"), idcg.rename("idcg")], axis=1).fillna(0)
    ndcg = result["dcg"].div(result["idcg"].where(result["idcg"] > 0))
    ndcg.name = "ndcg"
    return ndcg


def ndcg_at_k(frame: pd.DataFrame, scores: np.ndarray, k: int = K) -> float:
    per_group = ndcg_per_group(frame, scores, k)
    valid = per_group.dropna()
    return float(valid.mean()) if len(valid) else float("nan")


def paired_bootstrap(
    first: pd.Series,
    second: pd.Series,
    *,
    n_bootstrap: int = 10_000,
    seed: int = SEED,
) -> dict[str, float]:
    paired = pd.concat(
        [first.rename("first"), second.rename("second")], axis=1, join="inner"
    ).dropna()
    if paired.empty:
        raise ValueError("No common groups with non-zero IDCG for paired bootstrap")
    differences = (paired["second"] - paired["first"]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, 128):
        stop = min(start + 128, n_bootstrap)
        samples[start:stop] = rng.choice(
            differences, size=(stop - start, len(differences)), replace=True
        ).mean(axis=1)
    return {
        "n_groups": int(len(differences)),
        "mean_difference": float(differences.mean()),
        "standard_error": float(differences.std(ddof=1) / np.sqrt(len(differences)))
        if len(differences) > 1 else 0.0,
        "ci_95_low": float(np.quantile(samples, 0.025)),
        "ci_95_high": float(np.quantile(samples, 0.975)),
    }


def build_folds(train: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    hold_train, hold_valid = next(splitter.split(train, groups=train["search_id"]))
    folds = {
        "group_holdout": (hold_train, hold_valid),
        "temporal_fold_1": (
            np.flatnonzero(train["day"].between(0, 1).to_numpy()),
            np.flatnonzero(train["day"].eq(2).to_numpy()),
        ),
        "temporal_fold_2": (
            np.flatnonzero(train["day"].between(0, 2).to_numpy()),
            np.flatnonzero(train["day"].eq(3).to_numpy()),
        ),
        "temporal_fold_3": (
            np.flatnonzero(train["day"].between(0, 3).to_numpy()),
            np.flatnonzero(train["day"].eq(4).to_numpy()),
        ),
    }
    for name, (train_idx, valid_idx) in folds.items():
        overlap = set(train.iloc[train_idx]["search_id"]) & set(
            train.iloc[valid_idx]["search_id"]
        )
        if overlap:
            raise ValueError(f"{name} has {len(overlap)} search_id values in both splits")
    return folds


def tokenize(value) -> set[str]:
    if pd.isna(value):
        return set()
    return set(TOKEN_RE.findall(str(value).casefold()))


def fit_idf_corpora(
    frame: pd.DataFrame,
) -> tuple[dict[str, float], float, dict[str, float], float]:
    result = []
    for column in ("query", "title"):
        documents = pd.unique(frame[column].fillna("").astype(str).map(_normalize_text))
        document_tokens = [tokenize(value) for value in documents]
        document_tokens = [tokens for tokens in document_tokens if tokens]
        document_frequency = Counter()
        for tokens in document_tokens:
            document_frequency.update(tokens)
        document_count = len(document_tokens)
        unknown = float(np.log(document_count + 1.0) + 1.0)
        idf = {
            token: float(np.log((document_count + 1.0) / (frequency + 1.0)) + 1.0)
            for token, frequency in document_frequency.items()
        }
        result.extend((idf, unknown))
    return result[0], result[1], result[2], result[3]


def fit_idf(frame: pd.DataFrame) -> tuple[dict[str, float], float]:
    query_idf, query_unknown, _, _ = fit_idf_corpora(frame)
    return query_idf, query_unknown


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def build_features(train: pd.DataFrame, fit_frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = train.copy()
    fit_frame = frame if fit_frame is None else fit_frame

    frame["log1p_price"] = np.log1p(frame["price"].clip(lower=0))
    frame["log1p_item_age_days"] = np.log1p(frame["item_age_days"].clip(lower=0))
    frame["price_missing"] = frame["price"].isna().astype("int8")
    frame["item_age_missing"] = frame["item_age_days"].isna().astype("int8")

    group = frame.groupby("search_id", sort=False)
    fitting_groups = fit_frame.groupby("search_id", sort=False)
    varies_within_group = {
        column: fitting_groups[column].nunique(dropna=False).gt(1).any()
        for column in ("pctr", "price", "item_age_days")
    }
    if varies_within_group["pctr"]:
        frame["pctr_rank_in_search"] = group["pctr"].rank(
            method="dense", ascending=False
        )
        frame["pctr_percentile_in_search"] = group["pctr"].rank(
            pct=True, method="average"
        )
        frame["pctr_minus_search_mean"] = (
            frame["pctr"] - group["pctr"].transform("mean")
        )
        frame["pctr_vs_search_max"] = (
            frame["pctr"] / group["pctr"].transform("max").replace(0, np.nan)
        )
    if varies_within_group["price"]:
        frame["price_rank_in_search"] = group["price"].rank(
            method="dense", ascending=False
        )
        frame["price_vs_search_median"] = (
            frame["price"] / group["price"].transform("median").replace(0, np.nan)
        )
        frame["price_vs_search_mean"] = (
            frame["price"] / group["price"].transform("mean").replace(0, np.nan)
        )
    if varies_within_group["item_age_days"]:
        frame["item_age_vs_search_median"] = (
            frame["item_age_days"]
            / group["item_age_days"].transform("median").replace(0, np.nan)
        )
    frame["search_item_count"] = group["item_id"].transform("size")
    frame["search_price_std"] = group["price"].transform("std")
    frame["search_pctr_std"] = group["pctr"].transform("std")

    user_cols = [
        c for c in frame.columns
        if c.startswith("user_") or c == "price_vs_user_logcat_median_7d"
    ]
    for col in user_cols:
        if col in frame.columns:
            frame[f"{col}_missing"] = frame[col].isna().astype("int8")
    frame["has_recent_item_view"] = frame["user_item_hours_since_view"].notna().astype("int8")
    frame["log1p_item_hours_since_view"] = np.log1p(frame["user_item_hours_since_view"].fillna(-1).clip(lower=0))
    frame["log1p_logcat_hours_since_view"] = np.log1p(frame["user_logcat_hours_since_view"].fillna(-1).clip(lower=0))
    frame["pctr_x_user_views"] = frame["pctr"] * frame["user_views_7d"].fillna(0)
    frame["pctr_x_recent_item"] = frame["pctr"] * frame["has_recent_item_view"]
    frame["price_x_user_preference"] = frame["price"] * frame["price_vs_user_logcat_median_7d"].fillna(0)

    idf, unknown, title_idf, title_unknown = fit_idf_corpora(fit_frame)
    queries = frame["query"].fillna("").astype(str)
    titles = frame["title"].fillna("").astype(str)
    qnums = re.compile(r"\d+(?:[.,]\d+)?")
    @lru_cache(maxsize=250_000)
    def text_features(query_value: str, title_value: str) -> tuple[float, ...]:
        query = _normalize_text(query_value)
        title = _normalize_text(title_value)
        qt, tt = tokenize(query), tokenize(title)
        common_tokens = qt & tt
        common_count = len(common_tokens)
        qn, tn = set(qnums.findall(query)), set(qnums.findall(title))
        shorter = min(len(query), len(title))
        prefix = 0
        for left, right in zip(query, title):
            if left != right:
                break
            prefix += 1
        values = (
            float(common_count),
            common_count / len(qt) if qt else 0.0,
            common_count / len(qt | tt) if qt or tt else 0.0,
            sum(idf.get(token, unknown) for token in common_tokens),
            float(len(qn & tn)),
            float(common_count),
            float(query == title),
            prefix / shorter if shorter else 0.0,
            float(bool(qn & tn)),
            sum(title_idf.get(token, title_unknown) for token in tt),
        )
        return values

    columns = (
        "common_token_count",
        "query_token_coverage",
        "token_jaccard",
        "idf_weighted_token_overlap",
        "common_number_count",
        "common_alnum_count",
        "exact_normalized_match",
        "text_prefix_char_similarity",
        "has_common_number",
        "title_idf_sum",
    )
    text_values = np.empty((len(frame), len(columns)), dtype=np.float64)
    for row_index, (query, title) in enumerate(zip(queries, titles)):
        text_values[row_index] = text_features(query, title)
    for index, col in enumerate(columns):
        frame[col] = text_values[:, index]

    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    return frame


def base_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "search_id", "item_id", "target", "query", "title",
    }
    features = [
        c for c in frame.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(frame[c])
    ]
    selected = []
    seen = set()
    for column in features:
        series = frame[column]
        if series.nunique(dropna=False) <= 1:
            continue
        hashes = pd.util.hash_pandas_object(series, index=False).to_numpy()
        fingerprint = hashlib.blake2b(hashes.tobytes(), digest_size=16).digest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selected.append(column)
    return selected


def catboost_params() -> dict:
    return {
        "iterations": 900,
        "learning_rate": 0.05,
        "depth": 7,
        "l2_leaf_reg": 5.0,
        "random_seed": SEED,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "early_stopping_rounds": 80,
        "use_best_model": True,
        "thread_count": 4,
        "allow_writing_files": False,
        "verbose": False,
    }


def evaluate_and_save(
    exp_id: str,
    name: str,
    architecture: str,
    feature_set: str,
    params: dict,
    fold: str,
    valid_frame: pd.DataFrame,
    scores: np.ndarray,
    baseline: float,
    elapsed: float,
    feature_count: int,
    model_path: str,
) -> dict:
    ndcg = ndcg_at_k(valid_frame, scores)
    pred = valid_frame[["search_id", "item_id"]].copy()
    pred["score"] = scores
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    prediction_path = PRED_DIR / f"{exp_id}_{fold}.csv.gz"
    if prediction_path.exists():
        raise FileExistsError(f"Refusing to overwrite {prediction_path}")
    pred.to_csv(prediction_path, index=False)
    return {
        "ID": exp_id,
        "name": name,
        "architecture": architecture,
        "feature_set": feature_set,
        "parameters": json.dumps(params, ensure_ascii=False),
        "validation_scheme": fold,
        "NDCG@10": ndcg,
        "delta_vs_baseline": ndcg - baseline,
        "training_time_sec": elapsed,
        "prediction_time_sec": 0.0,
        "feature_count": feature_count,
        "model_path": model_path,
        "comments": "",
    }


def append_experiment_results(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_results = pd.DataFrame(records)
    if path.exists():
        existing = pd.read_csv(path)
        columns = list(dict.fromkeys([*existing.columns, *new_results.columns]))
        combined = pd.concat(
            [existing.reindex(columns=columns), new_results.reindex(columns=columns)],
            ignore_index=True,
        )
    else:
        combined = new_results
    temporary_path = path.with_name(path.name + ".tmp")
    combined.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="group_holdout")
    parser.add_argument("--skip-ranker", action="store_true")
    parser.add_argument("--skip-lightgbm", action="store_true")
    parser.add_argument("--ranker-only", action="store_true")
    parser.add_argument("--skip-final-training", action="store_true")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"item_id": "string"})
    folds = build_folds(train)
    if args.fold not in folds:
        raise ValueError(f"Unknown fold: {args.fold}")
    tr_idx, va_idx = folds[args.fold]
    tr = train.iloc[tr_idx].copy()
    va = train.iloc[va_idx].copy()

    tr_feat = build_features(tr, tr)
    va_feat = build_features(va, tr)
    features = base_feature_columns(tr_feat)

    baseline = ndcg_at_k(va, va["pctr"].to_numpy())
    print(f"Baseline pCTR {baseline:.6f}")
    results_path = ROOT / "experiments_v2" / "experiment_results.csv"
    results = []

    if args.ranker_only:
        tr_sorted = tr_feat.sort_values("search_id", kind="stable")
        va_sorted = va_feat.sort_values("search_id", kind="stable")
        tr_target_sorted = tr.sort_values("search_id", kind="stable")["target"]
        rank_params = {
            "iterations": 3000,
            "learning_rate": 0.05,
            "depth": 7,
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10;type=Base;denominator=LogPosition",
            "early_stopping_rounds": 100,
            "use_best_model": True,
            "random_seed": SEED,
            "thread_count": 4,
            "allow_writing_files": False,
            "verbose": False,
        }
        ranker = CatBoostRanker(**rank_params)
        t0 = time.time()
        from catboost import Pool
        train_pool = Pool(
            tr_sorted[features],
            label=tr_target_sorted,
            group_id=tr_sorted["search_id"].to_numpy(),
        )
        valid_pool = Pool(
            va_sorted[features],
            label=va.sort_values("search_id", kind="stable")["target"],
            group_id=va_sorted["search_id"].to_numpy(),
        )
        ranker.fit(train_pool, eval_set=valid_pool, verbose=False)
        rank_elapsed = time.time() - t0
        rank_scores_sorted = ranker.predict(va_sorted[features])
        rank_score_map = dict(zip(va_sorted.index, rank_scores_sorted))
        rank_scores_original = va_feat.index.map(rank_score_map).to_numpy()
        ranker_path = MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"
        if ranker_path.exists():
            raise FileExistsError(f"Refusing to overwrite {ranker_path}")
        ranker.save_model(str(ranker_path))
        result = evaluate_and_save(
            "cb_rank_D", "CatBoost Ranker YetiRank D", "CatBoostRanker", "D_all",
            rank_params, args.fold, va, rank_scores_original, baseline, rank_elapsed,
            len(features), str(ranker_path),
        )
        result["best_iteration"] = ranker.get_best_iteration() + 1
        results.append(result)
        append_experiment_results(results_path, results)
        print(f"Temporal ranker NDCG@10: {result['NDCG@10']:.6f}")
        return

    # CatBoost Regressor and multiclass Classifier on the complete D-style feature set.
    reg_params = catboost_params()
    reg_params["random_seed"] = SEED
    reg = CatBoostRegressor(**reg_params)
    t0 = time.time()
    reg.fit(tr_feat[features], tr["target"], eval_set=(va_feat[features], va["target"]), verbose=False)
    reg_elapsed = time.time() - t0
    reg_scores = reg.predict(va_feat[features])
    reg_path = MODEL_DIR / f"catboost_regressor_{args.fold}.cbm"
    if reg_path.exists():
        raise FileExistsError(f"Refusing to overwrite {reg_path}")
    reg.save_model(str(reg_path))
    results.append(evaluate_and_save(
        "cb_reg_D", "CatBoost Regressor D", "CatBoostRegressor", "D_all",
        reg_params, args.fold, va, reg_scores, baseline, reg_elapsed,
        len(features), str(reg_path),
    ))
    del reg

    clf_params = {
        "iterations": 900,
        "learning_rate": 0.05,
        "depth": 7,
        "l2_leaf_reg": 5.0,
        "random_seed": SEED,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "early_stopping_rounds": 80,
        "use_best_model": True,
        "thread_count": 4,
        "allow_writing_files": False,
        "verbose": False,
    }
    clf = CatBoostClassifier(**clf_params)
    t0 = time.time()
    clf.fit(tr_feat[features], tr["target"], eval_set=(va_feat[features], va["target"]), verbose=False)
    clf_elapsed = time.time() - t0
    proba = clf.predict_proba(va_feat[features])
    classes = list(clf.classes_)
    clf_scores = np.zeros(len(proba))
    for i, cls in enumerate(classes):
        cls = int(cls)
        if cls == 1:
            clf_scores += proba[:, i]
        elif cls == 3:
            clf_scores += 3.0 * proba[:, i]
    clf_path = MODEL_DIR / f"catboost_classifier_{args.fold}.cbm"
    if clf_path.exists():
        raise FileExistsError(f"Refusing to overwrite {clf_path}")
    clf.save_model(str(clf_path))
    results.append(evaluate_and_save(
        "cb_clf_D", "CatBoost Classifier D", "CatBoostClassifier", "D_all",
        clf_params, args.fold, va, clf_scores, baseline, clf_elapsed,
        len(features), str(clf_path),
    ))

    if not args.skip_lightgbm:
        tr_sorted = tr_feat.sort_values("search_id", kind="stable").copy()
        va_sorted = va_feat.sort_values("search_id", kind="stable").copy()
        tr_target = tr.sort_values("search_id", kind="stable")["target"].map({0: 0, 1: 1, 3: 2}).to_numpy()
        va_target = va.sort_values("search_id", kind="stable")["target"].map({0: 0, 1: 1, 3: 2}).to_numpy()
        tr_groups = tr_sorted.groupby("search_id", sort=False).size().to_numpy()
        va_groups = va_sorted.groupby("search_id", sort=False).size().to_numpy()
        lgb_params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "label_gain": [0, 1, 3],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "n_estimators": 800,
            "random_state": SEED,
            "n_jobs": 4,
        }
        lgb = LGBMRanker(**lgb_params)
        t0 = time.time()
        lgb.fit(
            tr_sorted[features], tr_target,
            group=tr_groups,
            eval_set=[(va_sorted[features], va_target.map if False else va_target)],
            eval_group=[va_groups],
            eval_metric="ndcg",
            callbacks=[],
        )
        lgb_elapsed = time.time() - t0
        lgb_scores = lgb.predict(va_sorted[features])
        va_sorted_pred = va.sort_values("search_id", kind="stable").reset_index(drop=True)
        # Map by original row keys to avoid a sort alignment bug.
        score_map = dict(zip(va_sorted.index, lgb_scores))
        lgb_scores_original = va_feat.index.map(score_map).to_numpy()
        lgb_path = MODEL_DIR / f"lightgbm_lambdarank_{args.fold}.txt"
        if lgb_path.exists():
            raise FileExistsError(f"Refusing to overwrite {lgb_path}")
        lgb.booster_.save_model(str(lgb_path))
        results.append(evaluate_and_save(
            "lgb_rank_D", "LightGBM LambdaRank D", "LightGBM LambdaRank", "D_all",
            lgb_params, args.fold, va, lgb_scores_original, baseline, lgb_elapsed,
            len(features), str(lgb_path),
        ))
        del lgb
        gc.collect()

    if not args.skip_ranker:
        tr_sorted = tr_feat.sort_values("search_id", kind="stable")
        va_sorted = va_feat.sort_values("search_id", kind="stable")
        tr_target_sorted = tr.sort_values("search_id", kind="stable")["target"]
        tr_group = tr_sorted["search_id"].to_numpy()
        rank_params = {
            "iterations": 3000,
            "learning_rate": 0.05,
            "depth": 7,
            "loss_function": "YetiRank",
            "eval_metric": "NDCG:top=10;type=Base;denominator=LogPosition",
            "early_stopping_rounds": 100,
            "use_best_model": True,
            "random_seed": SEED,
            "thread_count": 4,
            "allow_writing_files": False,
            "verbose": False,
        }
        ranker = CatBoostRanker(**rank_params)
        from catboost import Pool
        train_pool = Pool(
            tr_sorted[features],
            label=tr_target_sorted,
            group_id=tr_sorted["search_id"].to_numpy(),
        )
        valid_pool = Pool(
            va_sorted[features],
            label=va.sort_values("search_id", kind="stable")["target"],
            group_id=va_sorted["search_id"].to_numpy(),
        )
        t0 = time.time()
        ranker.fit(train_pool, eval_set=valid_pool, verbose=False)
        rank_elapsed = time.time() - t0
        rank_scores_sorted = ranker.predict(va_sorted[features])
        rank_score_map = dict(zip(va_sorted.index, rank_scores_sorted))
        rank_scores_original = va_feat.index.map(rank_score_map).to_numpy()
        ranker_path = MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"
        if ranker_path.exists():
            raise FileExistsError(f"Refusing to overwrite {ranker_path}")
        ranker.save_model(str(ranker_path))
        rank_result = evaluate_and_save(
            "cb_rank_D", "CatBoost Ranker YetiRank D", "CatBoostRanker", "D_all",
            rank_params, args.fold, va, rank_scores_original, baseline, rank_elapsed,
            len(features), str(ranker_path),
        )
        rank_result["best_iteration"] = ranker.get_best_iteration() + 1
        results.append(rank_result)

    append_experiment_results(results_path, results)

    if args.skip_final_training:
        return
    raise RuntimeError(
        "Automatic regressor/classifier finalization is disabled. "
        "Use src/finalize_ranker.py after completing a three-fold v2 ranker family."
    )

if __name__ == "__main__":
    run()
