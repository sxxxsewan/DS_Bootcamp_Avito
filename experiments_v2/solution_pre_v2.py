from __future__ import annotations

if __name__ == "__main__":
    raise RuntimeError(
        "Archived pre-v2 solution; running it could overwrite Champion artifacts."
    )

import argparse
import gc
import json
import re
import time
from collections import Counter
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
MODEL_DIR = ROOT / "models"
PRED_DIR = ROOT / "validation_predictions"
TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def ndcg_at_k(frame: pd.DataFrame, scores: np.ndarray, k: int = K) -> float:
    frame = frame[["search_id", "item_id", "target"]].copy()
    ranked = pd.DataFrame(
        {
            "search_id": frame["search_id"].to_numpy(),
            "item_id": frame["item_id"].astype("string").to_numpy(),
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
    result = result.loc[result["idcg"] > 0]
    return float((result["dcg"] / result["idcg"]).mean()) if len(result) else float("nan")


def build_folds(train: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    hold_train, hold_valid = next(splitter.split(train, groups=train["search_id"]))
    return {
        "group_holdout": (hold_train, hold_valid),
        "temporal_fold_1": (
            np.flatnonzero(train["day"].between(0, 2).to_numpy()),
            np.flatnonzero(train["day"].eq(3).to_numpy()),
        ),
        "temporal_fold_2": (
            np.flatnonzero(train["day"].between(0, 3).to_numpy()),
            np.flatnonzero(train["day"].eq(4).to_numpy()),
        ),
    }


def tokenize(value) -> set[str]:
    if pd.isna(value):
        return set()
    return set(TOKEN_RE.findall(str(value).casefold()))


def fit_idf(frame: pd.DataFrame) -> tuple[dict[str, float], float]:
    df = Counter()
    count = 0
    for col in ("query", "title"):
        for value in pd.unique(frame[col].fillna("")):
            tokens = tokenize(value)
            if tokens:
                count += 1
                df.update(tokens)
    unknown = float(np.log((count + 1.0) / 1.0))
    idf = {token: float(np.log((count + 1.0) / (freq + 1.0)) + 1.0) for token, freq in df.items()}
    return idf, unknown


def build_features(train: pd.DataFrame, fit_frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = train.copy()
    fit_frame = frame if fit_frame is None else fit_frame

    frame["log1p_price"] = np.log1p(frame["price"].clip(lower=0))
    frame["log1p_item_age_days"] = np.log1p(frame["item_age_days"].clip(lower=0))
    frame["price_missing"] = frame["price"].isna().astype("int8")
    frame["item_age_missing"] = frame["item_age_days"].isna().astype("int8")

    group = frame.groupby("search_id", sort=False)
    frame["pctr_rank_in_search"] = group["pctr"].rank(method="dense", ascending=False)
    frame["pctr_percentile_in_search"] = group["pctr"].rank(pct=True, method="average")
    frame["price_rank_in_search"] = group["price"].rank(method="dense", ascending=False)
    frame["price_vs_search_median"] = frame["price"] / group["price"].transform("median").replace(0, np.nan)
    frame["price_vs_search_mean"] = frame["price"] / group["price"].transform("mean").replace(0, np.nan)
    frame["item_age_vs_search_median"] = frame["item_age_days"] / group["item_age_days"].transform("median").replace(0, np.nan)
    frame["pctr_minus_search_mean"] = frame["pctr"] - group["pctr"].transform("mean")
    frame["pctr_vs_search_max"] = frame["pctr"] / group["pctr"].transform("max").replace(0, np.nan)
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

    idf, unknown = fit_idf(fit_frame)
    queries = frame["query"].fillna("").astype(str)
    titles = frame["title"].fillna("").astype(str)
    common = []
    coverage = []
    jaccard = []
    idf_overlap = []
    number_match = []
    alnum_match = []
    exact_normalized = []
    char_similarity = []
    qnums = re.compile(r"\d+(?:[.,]\d+)?")

    for query, title in zip(queries.str.casefold(), titles.str.casefold()):
        qt = tokenize(query)
        tt = tokenize(title)
        common_count = len(qt & tt)
        common.append(common_count)
        coverage.append(common_count / len(qt) if qt else 0.0)
        jaccard.append(common_count / len(qt | tt) if qt or tt else 0.0)
        idf_overlap.append(sum(idf.get(t, unknown) for t in qt & tt))
        qn = set(qnums.findall(query))
        tn = set(qnums.findall(title))
        number_match.append(len(qn & tn))
        alnum_match.append(common_count)
        exact_normalized.append(float(re.sub(r"\s+", " ", query).strip() == re.sub(r"\s+", " ", title).strip()))
        shorter = min(len(query), len(title))
        prefix = 0
        for a, b in zip(query, title):
            if a != b:
                break
            prefix += 1
        char_similarity.append(prefix / shorter if shorter else 0.0)

    frame["common_token_count"] = common
    frame["query_token_coverage"] = coverage
    frame["token_jaccard"] = jaccard
    frame["idf_weighted_token_overlap"] = idf_overlap
    frame["common_number_count"] = number_match
    frame["common_alnum_count"] = alnum_match
    frame["exact_normalized_match"] = exact_normalized
    frame["text_prefix_char_similarity"] = char_similarity

    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    return frame


def base_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "search_id", "item_id", "target", "query", "title",
    }
    return [
        c for c in frame.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(frame[c])
    ]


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
    pred.to_csv(PRED_DIR / f"{exp_id}_{fold}.csv.gz", index=False)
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
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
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
    results_path = ROOT / "experiment_results.csv"
    results = []

    if args.ranker_only:
        tr_sorted = tr_feat.sort_values("search_id", kind="stable")
        va_sorted = va_feat.sort_values("search_id", kind="stable")
        tr_target_sorted = tr.sort_values("search_id", kind="stable")["target"]
        rank_params = {
            "iterations": 700,
            "learning_rate": 0.05,
            "depth": 7,
            "loss_function": "YetiRank",
            "random_seed": SEED,
            "thread_count": 4,
            "allow_writing_files": False,
            "verbose": False,
        }
        ranker = CatBoostRanker(**rank_params)
        t0 = time.time()
        ranker.fit(tr_sorted[features], tr_target_sorted, group_id=tr_sorted["search_id"].to_numpy())
        rank_elapsed = time.time() - t0
        rank_scores_sorted = ranker.predict(va_sorted[features])
        rank_score_map = dict(zip(va_sorted.index, rank_scores_sorted))
        rank_scores_original = va_feat.index.map(rank_score_map).to_numpy()
        ranker.save_model(str(MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"))
        result = evaluate_and_save(
            "cb_rank_D", "CatBoost Ranker YetiRank D", "CatBoostRanker", "D_all",
            rank_params, args.fold, va, rank_scores_original, baseline, rank_elapsed,
            len(features), str(MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"),
        )
        results.append(result)
        pd.DataFrame(results).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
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
    reg.save_model(str(MODEL_DIR / f"catboost_regressor_{args.fold}.cbm"))
    results.append(evaluate_and_save(
        "cb_reg_D", "CatBoost Regressor D", "CatBoostRegressor", "D_all",
        reg_params, args.fold, va, reg_scores, baseline, reg_elapsed,
        len(features), str(MODEL_DIR / f"catboost_regressor_{args.fold}.cbm"),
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
    clf.save_model(str(MODEL_DIR / f"catboost_classifier_{args.fold}.cbm"))
    results.append(evaluate_and_save(
        "cb_clf_D", "CatBoost Classifier D", "CatBoostClassifier", "D_all",
        clf_params, args.fold, va, clf_scores, baseline, clf_elapsed,
        len(features), str(MODEL_DIR / f"catboost_classifier_{args.fold}.cbm"),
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
        lgb.booster_.save_model(str(MODEL_DIR / f"lightgbm_lambdarank_{args.fold}.txt"))
        results.append(evaluate_and_save(
            "lgb_rank_D", "LightGBM LambdaRank D", "LightGBM LambdaRank", "D_all",
            lgb_params, args.fold, va, lgb_scores_original, baseline, lgb_elapsed,
            len(features), str(MODEL_DIR / f"lightgbm_lambdarank_{args.fold}.txt"),
        ))
        del lgb
        gc.collect()

    if not args.skip_ranker:
        tr_sorted = tr_feat.sort_values("search_id", kind="stable")
        va_sorted = va_feat.sort_values("search_id", kind="stable")
        tr_target_sorted = tr.sort_values("search_id", kind="stable")["target"]
        tr_group = tr_sorted["search_id"].to_numpy()
        rank_params = {
            "iterations": 700,
            "learning_rate": 0.05,
            "depth": 7,
            "loss_function": "YetiRank",
            "random_seed": SEED,
            "thread_count": 4,
            "allow_writing_files": False,
            "verbose": False,
        }
        ranker = CatBoostRanker(**rank_params)
        t0 = time.time()
        ranker.fit(tr_sorted[features], tr_target_sorted, group_id=tr_group)
        rank_elapsed = time.time() - t0
        rank_scores_sorted = ranker.predict(va_sorted[features])
        rank_score_map = dict(zip(va_sorted.index, rank_scores_sorted))
        rank_scores_original = va_feat.index.map(rank_score_map).to_numpy()
        ranker.save_model(str(MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"))
        results.append(evaluate_and_save(
            "cb_rank_D", "CatBoost Ranker YetiRank D", "CatBoostRanker", "D_all",
            rank_params, args.fold, va, rank_scores_original, baseline, rank_elapsed,
            len(features), str(MODEL_DIR / f"catboost_ranker_{args.fold}.cbm"),
        ))

    pd.DataFrame(results).to_csv(results_path, index=False)

    if args.skip_final_training:
        return

    # Final training on all train data with CatBoost Regressor and Classifier.
    full_feat = build_features(train, train)
    test_feat = build_features(test, train)
    full_features = base_feature_columns(full_feat)
    reg_full = CatBoostRegressor(**reg_params)
    reg_full.fit(full_feat[full_features], train["target"], verbose=False)
    reg_full.save_model(str(MODEL_DIR / "catboost_regressor_full.cbm"))

    clf_full = CatBoostClassifier(**clf_params)
    clf_full.fit(full_feat[full_features], train["target"], verbose=False)
    clf_full.save_model(str(MODEL_DIR / "catboost_classifier_full.cbm"))

    reg_test = reg_full.predict(test_feat[full_features])
    clf_proba = clf_full.predict_proba(test_feat[full_features])
    clf_test = np.zeros(len(clf_proba))
    for i, cls in enumerate(clf_full.classes_):
        cls = int(cls)
        if cls == 1:
            clf_test += clf_proba[:, i]
        elif cls == 3:
            clf_test += 3.0 * clf_proba[:, i]

    best_validation = max(results, key=lambda r: r["NDCG@10"])
    if best_validation["ID"] == "cb_clf_D":
        final_score = clf_test
    elif best_validation["ID"] == "cb_reg_D":
        final_score = reg_test
    else:
        final_score = (reg_test + clf_test) / 2.0

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"search_id": "string", "item_id": "string"})
    submission = test[["search_id", "item_id"]].copy()
    submission["score"] = final_score
    submission = sample[["search_id", "item_id"]].merge(
        submission, on=["search_id", "item_id"], how="left", validate="one_to_one"
    )
    if submission["score"].isna().any() or not np.isfinite(submission["score"]).all():
        raise RuntimeError("Submission contains missing or infinite scores")
    submission.to_csv(ROOT / "submission.csv", index=False)
    print("Best validation:", best_validation["name"], f"{best_validation['NDCG@10']:.6f}")
    print("Submission rows:", len(submission))


if __name__ == "__main__":
    run()
