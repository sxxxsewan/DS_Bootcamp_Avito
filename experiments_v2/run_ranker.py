from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments_v2"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from solution import (  # noqa: E402
    SEED,
    append_experiment_results,
    base_feature_columns,
    build_features,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)

from feature_engineering import (  # noqa: E402
    add_duplicate_features,
    add_group_relative_features,
    add_text_features,
)

V2 = ROOT / "experiments_v2"
MODEL_DIR = V2 / "models"
PRED_DIR = V2 / "validation_predictions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one isolated CatBoostRanker validation experiment."
    )
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3", "group_holdout"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--loss", choices=["classic", "ndcg"], default="classic")
    parser.add_argument(
        "--relevance", choices=["original", "graded2", "graded5"], default="original"
    )
    parser.add_argument("--positive-only", action="store_true")
    parser.add_argument("--drop-day", action="store_true")
    parser.add_argument(
        "--feature-set",
        choices=["D", "group_relative", "char_bm25", "duplicates", "all"],
        default="D",
    )
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--thread-count", type=int, default=4)
    return parser.parse_args()


def _feature_frames(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    fit: pd.DataFrame,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_features = build_features(train, fit)
    valid_features = build_features(valid, fit)
    if feature_set in {"char_bm25", "all"}:
        train_features = add_text_features(train_features, fit)
        valid_features = add_text_features(valid_features, fit)
    if feature_set in {"duplicates", "all"}:
        train_features = add_duplicate_features(train_features)
        valid_features = add_duplicate_features(valid_features)
    if feature_set in {"group_relative", "all"}:
        base = base_feature_columns(train_features)
        relative_candidates = [
            column for column in base
            if column in {
                "pctr", "price", "item_age_days", "user_item_views_7d",
                "common_token_count", "query_token_coverage", "token_jaccard",
                "idf_weighted_token_overlap", "bm25", "char_3gram_jaccard",
            } or column.startswith("user_")
        ]
        train_features = add_group_relative_features(
            train_features, relative_candidates
        )
        valid_features = add_group_relative_features(
            valid_features, relative_candidates
        )
    return train_features, valid_features


def _mapped_relevance(target: pd.Series, mode: str) -> np.ndarray:
    if mode == "original":
        return target.to_numpy()
    if mode == "graded2":
        mapping = {0: 0, 1: 1, 3: 2}
    else:
        mapping = {0: 0, 1: 1, 3: 5}
    unknown = set(target.dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected relevance values: {sorted(unknown)}")
    return target.map(mapping).to_numpy()


def _aligned_champion(
    fold: str, valid: pd.DataFrame, scores: np.ndarray
) -> dict[str, float] | None:
    champion_folds = {
        "temporal_fold_2": "temporal_fold_1",
        "temporal_fold_3": "temporal_fold_2",
    }
    if fold not in champion_folds:
        return None
    path = (
        ROOT / "validation_predictions"
        / f"cb_rank_D_{champion_folds[fold]}.csv.gz"
    )
    if not path.exists():
        return None
    champion = pd.read_csv(
        path, dtype={"search_id": "string", "item_id": "string"}
    )
    current = valid[["search_id", "item_id", "target"]].copy()
    current["search_id"] = current["search_id"].astype("string")
    current["item_id"] = current["item_id"].astype("string")
    current["score_v2"] = scores
    merged = current.merge(
        champion[["search_id", "item_id", "score"]].rename(
            columns={"score": "score_champion"}
        ),
        on=["search_id", "item_id"],
        how="left",
        validate="one_to_one",
    )
    if merged["score_champion"].isna().any() or len(merged) != len(valid):
        raise ValueError("Champion predictions do not match validation key pairs")
    return paired_bootstrap(
        ndcg_per_group(merged, merged["score_champion"].to_numpy()),
        ndcg_per_group(merged, merged["score_v2"].to_numpy()),
    )


def main() -> None:
    args = parse_args()
    if args.iterations < 1 or args.early_stopping_rounds < 1:
        raise ValueError("iterations and early stopping rounds must be positive")
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4 to respect the project resource limit")

    experiment_id = args.experiment_id
    paths = {
        "model": MODEL_DIR / f"{experiment_id}.cbm",
        "predictions": PRED_DIR / f"{experiment_id}_{args.fold}.csv.gz",
        "config": V2 / "configs" / f"{experiment_id}_{args.fold}.json",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    splits = build_folds(train)
    train_idx, valid_idx = splits[args.fold]
    raw_train = train.iloc[train_idx].copy()
    valid = train.iloc[valid_idx].copy()
    if raw_train["search_id"].isin(valid["search_id"]).any():
        raise ValueError("Validation group leakage: search_id overlaps train and validation")

    if args.positive_only:
        positive_groups = raw_train.groupby("search_id")["target"].sum()
        keep = positive_groups[positive_groups > 0].index
        fit = raw_train.loc[raw_train["search_id"].isin(keep)].copy()
    else:
        fit = raw_train

    train_features, valid_features = _feature_frames(fit, valid, fit, args.feature_set)
    features = base_feature_columns(train_features)
    if args.drop_day:
        features = [column for column in features if column != "day"]
    missing_valid = set(features) - set(valid_features.columns)
    if missing_valid:
        raise ValueError(f"Validation features missing: {sorted(missing_valid)}")
    if not features:
        raise ValueError("No numeric training features selected")

    train_order = train_features.sort_values("search_id", kind="stable").index
    valid_order = valid_features.sort_values("search_id", kind="stable").index
    train_sorted = train_features.loc[train_order]
    valid_sorted = valid_features.loc[valid_order]
    valid_sorted_raw = valid.loc[valid_order]
    training_target = _mapped_relevance(
        fit.loc[train_order, "target"], args.relevance
    )
    objective = (
        "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"
        if args.loss == "ndcg"
        else "YetiRank"
    )
    metric = "NDCG:top=10;type=Base;denominator=LogPosition"
    train_pool = Pool(
        train_sorted[features],
        label=training_target,
        group_id=train_sorted["search_id"].to_numpy(),
    )
    valid_pool = Pool(
        valid_sorted[features],
        label=valid_sorted_raw["target"].to_numpy(),
        group_id=valid_sorted["search_id"].to_numpy(),
    )
    parameters = {
        "iterations": args.iterations,
        "learning_rate": 0.05,
        "depth": 7,
        "l2_leaf_reg": 5.0,
        "loss_function": objective,
        "eval_metric": metric,
        "early_stopping_rounds": args.early_stopping_rounds,
        "use_best_model": True,
        "random_seed": SEED,
        "thread_count": args.thread_count,
        "allow_writing_files": False,
        "verbose": 100,
    }
    ranker = CatBoostRanker(**parameters)
    start = time.perf_counter()
    ranker.fit(train_pool, eval_set=valid_pool)
    training_seconds = time.perf_counter() - start

    valid_scores_sorted = ranker.predict(valid_sorted[features])
    score_map = pd.Series(valid_scores_sorted, index=valid_order)
    scores = score_map.reindex(valid.index).to_numpy()
    ndcg = ndcg_at_k(valid, scores)
    per_group = ndcg_per_group(valid, scores)
    champion_stats = _aligned_champion(args.fold, valid, scores)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    ranker.save_model(str(paths["model"]))
    predictions = valid[["search_id", "item_id", "target"]].copy()
    predictions["score"] = scores
    predictions["ndcg"] = predictions["search_id"].map(per_group)
    predictions.to_csv(paths["predictions"], index=False, compression="gzip", mode="x")
    config = {
        "experiment_id": experiment_id,
        "fold": args.fold,
        "features": features,
        "feature_set": args.feature_set,
        "training_uses_positive_queries_only": args.positive_only,
        "training_relevance": args.relevance,
        "day_feature_included": not args.drop_day,
        "objective_mode": args.loss,
        "train_rows": len(fit),
        "validation_rows": len(valid),
        "train_groups": int(fit["search_id"].nunique()),
        "validation_groups": int(valid["search_id"].nunique()),
        "drop_day": args.drop_day,
        "evaluation_relevance": "original target 0/1/3",
        "parameters": parameters,
        "best_iteration": int(ranker.get_best_iteration()) + 1,
        "training_time_sec": training_seconds,
        "validation_ndcg_at_10": ndcg,
        "champion_comparison": champion_stats,
        "model_path": str(paths["model"]),
        "prediction_path": str(paths["predictions"]),
    }
    paths["config"].write_text(json.dumps(config, indent=2, ensure_ascii=False))

    record = {
        "experiment_id": experiment_id,
        "name": f"CatBoostRanker {args.loss} {args.feature_set}",
        "architecture": "CatBoostRanker",
        "feature_set": args.feature_set,
        "training_uses_positive_queries_only": args.positive_only,
        "training_relevance": args.relevance,
        "day_feature_included": not args.drop_day,
        "objective_mode": args.loss,
        "parameters": json.dumps(parameters, ensure_ascii=False),
        "validation_scheme": args.fold,
        "NDCG@10": ndcg,
        "delta_vs_champion": (
            champion_stats["mean_difference"] if champion_stats else np.nan
        ),
        "paired_bootstrap_se": (
            champion_stats["standard_error"] if champion_stats else np.nan
        ),
        "paired_bootstrap_ci_95_low": (
            champion_stats["ci_95_low"] if champion_stats else np.nan
        ),
        "paired_bootstrap_ci_95_high": (
            champion_stats["ci_95_high"] if champion_stats else np.nan
        ),
        "paired_bootstrap_n_groups": (
            champion_stats["n_groups"] if champion_stats else 0
        ),
        "training_time_sec": training_seconds,
        "best_iteration": config["best_iteration"],
        "feature_count": len(features),
        "model_path": str(paths["model"]),
        "prediction_path": str(paths["predictions"]),
        "config_path": str(paths["config"]),
        "comments": (
            "Champion paired comparison on identical temporal validation groups"
            if champion_stats else "No identical-fold Champion predictions available"
        ),
    }
    append_experiment_results(V2 / "experiment_results.csv", [record])
    print(json.dumps({
        "experiment_id": experiment_id,
        "fold": args.fold,
        "ndcg_at_10": ndcg,
        "best_iteration": config["best_iteration"],
        "training_time_sec": round(training_seconds, 2),
        "champion_comparison": champion_stats,
        "artifacts": {key: str(value) for key, value in paths.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
