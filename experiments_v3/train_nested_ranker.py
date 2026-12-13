from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    SEED,
    append_experiment_results,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)

from experiments_v3.train_ranker import build_feature_pair  # noqa: E402

V3 = ROOT / "experiments_v3"
CHAMPION_FILE = {
    "temporal_fold_2": "cb_rank_D_temporal_fold_1.csv.gz",
    "temporal_fold_3": "cb_rank_D_temporal_fold_2.csv.gz",
}


def paired_champion(valid: pd.DataFrame, scores: np.ndarray, fold: str):
    if fold not in CHAMPION_FILE:
        return None
    champion_path = ROOT / "validation_predictions" / CHAMPION_FILE[fold]
    champion = pd.read_csv(
        champion_path, dtype={"search_id": "string", "item_id": "string"}
    )
    scored = valid[["search_id", "item_id", "target"]].copy()
    scored["search_id"] = scored["search_id"].astype("string")
    scored["item_id"] = scored["item_id"].astype("string")
    scored["score_v3"] = scores
    merged = scored.merge(
        champion[["search_id", "item_id", "score"]].rename(
            columns={"score": "score_champion"}
        ),
        on=["search_id", "item_id"],
        how="left",
        validate="one_to_one",
    )
    if merged["score_champion"].isna().any():
        raise ValueError("Champion validation keys mismatch")
    return paired_bootstrap(
        ndcg_per_group(merged, merged["score_champion"].to_numpy()),
        ndcg_per_group(merged, merged["score_v3"].to_numpy()),
    )


def pool_for(features: pd.DataFrame, rows: pd.DataFrame, columns: list[str]) -> Pool:
    ordered_index = features.sort_values("search_id", kind="stable").index
    ordered = features.loc[ordered_index]
    ordered_rows = rows.loc[ordered_index]
    return Pool(
        ordered[columns],
        label=ordered_rows["target"].to_numpy(),
        group_id=ordered["search_id"].to_numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nested temporal early stopping, followed by refit and untouched outer evaluation."
    )
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--feature-set", choices=[
        "D", "char_ngrams", "bm25", "group_relative_text", "all_text"
    ], default="D")
    parser.add_argument("--text-variant", choices=["normalized", "raw"], default="normalized")
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--random-seed", type=int, default=SEED)
    parser.add_argument("--max-iterations", type=int, default=1500)
    parser.add_argument("--thread-count", type=int, default=4)
    args = parser.parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    model_path = V3 / "models" / f"{args.experiment_id}.cbm"
    fold = args.fold
    prediction_path = V3 / "validation_predictions" / f"{args.experiment_id}_{fold}.csv.gz"
    config_path = V3 / "configs" / f"{args.experiment_id}_{fold}.json"
    for path in (model_path, prediction_path, config_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    outer_train_idx, outer_valid_idx = build_folds(data)[fold]
    outer_train = data.iloc[outer_train_idx].copy()
    outer_valid = data.iloc[outer_valid_idx].copy()
    inner_day = int(outer_train["day"].max())
    inner_train = outer_train.loc[outer_train["day"] < inner_day].copy()
    inner_valid = outer_train.loc[outer_train["day"] == inner_day].copy()
    if inner_train.empty or inner_valid.empty:
        raise ValueError(f"Cannot create inner temporal holdout at day {inner_day}")

    metric = "NDCG:top=10;type=Base;denominator=LogPosition"
    inner_features, inner_valid_features, inner_columns = build_feature_pair(
        inner_train, inner_valid, inner_train, args.feature_set, args.text_variant
    )
    if not inner_columns:
        raise ValueError("No features selected for inner model")
    inner_train_pool = pool_for(inner_features, inner_train, inner_columns)
    inner_valid_pool = pool_for(
        inner_valid_features, inner_valid, inner_columns
    )
    params = {
        "iterations": args.max_iterations,
        "learning_rate": args.learning_rate,
        "depth": args.depth,
        "l2_leaf_reg": args.l2_leaf_reg,
        "loss_function": "YetiRank",
        "eval_metric": metric,
        "early_stopping_rounds": 100,
        "use_best_model": True,
        "random_seed": args.random_seed,
        "thread_count": args.thread_count,
        "allow_writing_files": False,
        "verbose": 100,
    }
    selector = CatBoostRanker(**params)
    start = time.perf_counter()
    selector.fit(
        inner_train_pool,
        eval_set=inner_valid_pool,
        early_stopping_rounds=100,
        use_best_model=True,
    )
    selection_seconds = time.perf_counter() - start
    best_iteration = int(selector.get_best_iteration()) + 1
    del selector, inner_train_pool, inner_valid_pool, inner_features, inner_valid_features

    outer_features, outer_valid_features, outer_columns = build_feature_pair(
        outer_train, outer_valid, outer_train, args.feature_set, args.text_variant
    )
    if outer_columns != inner_columns:
        raise ValueError("Inner and outer feature schemas differ")
    final_parameters = dict(params)
    final_parameters.pop("eval_metric")
    final_parameters.pop("early_stopping_rounds")
    final_parameters.pop("use_best_model")
    final_parameters.update({"iterations": best_iteration})
    final_model = CatBoostRanker(**final_parameters)
    outer_train_pool = pool_for(outer_features, outer_train, outer_columns)
    start = time.perf_counter()
    final_model.fit(outer_train_pool)
    refit_seconds = time.perf_counter() - start
    valid_order = outer_valid_features.sort_values("search_id", kind="stable").index
    valid_sorted = outer_valid_features.loc[valid_order]
    sorted_scores = final_model.predict(valid_sorted[outer_columns])
    scores = pd.Series(sorted_scores, index=valid_order).reindex(outer_valid.index).to_numpy()
    metric_value = ndcg_at_k(outer_valid, scores)
    paired = paired_champion(outer_valid, scores, fold)
    per_group = ndcg_per_group(outer_valid, scores)

    V3.joinpath("models").mkdir(parents=True, exist_ok=True)
    V3.joinpath("validation_predictions").mkdir(parents=True, exist_ok=True)
    V3.joinpath("configs").mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))
    prediction = outer_valid[["search_id", "item_id", "target"]].copy()
    prediction["score"] = scores
    prediction["ndcg"] = prediction["search_id"].map(per_group)
    prediction.to_csv(prediction_path, index=False, compression="gzip", mode="x")
    config = {
        "experiment_id": args.experiment_id,
        "hypothesis": "Nested temporal early stopping avoids using outer validation for tree count.",
        "outer_fold": fold,
        "inner_train_days": sorted(inner_train["day"].unique().tolist()),
        "inner_validation_days": sorted(inner_valid["day"].unique().tolist()),
        "outer_train_days": sorted(outer_train["day"].unique().tolist()),
        "outer_validation_days": sorted(outer_valid["day"].unique().tolist()),
        "feature_set": args.feature_set,
        "text_variant": args.text_variant,
        "features": outer_columns,
        "parameters": final_parameters,
        "best_iteration_from_inner_fold": best_iteration,
        "inner_selection_time_sec": selection_seconds,
        "outer_refit_time_sec": refit_seconds,
        "outer_validation_ndcg_at_10": metric_value,
        "paired_champion": paired,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    with config_path.open("x", encoding="utf-8") as output:
        json.dump(config, output, ensure_ascii=False, indent=2)
    append_experiment_results(V3 / "experiment_results.csv", [{
        "experiment_id": args.experiment_id,
        "hypothesis": config["hypothesis"],
        "architecture": "CatBoostRanker nested temporal",
        "feature_set": args.feature_set,
        "text_variant": args.text_variant,
        "parameters": json.dumps(final_parameters, ensure_ascii=False),
        "validation_scheme": fold,
        "NDCG@10": metric_value,
        "delta_vs_champion": paired["mean_difference"] if paired else np.nan,
        "paired_bootstrap_se": paired["standard_error"] if paired else np.nan,
        "paired_bootstrap_ci_95_low": paired["ci_95_low"] if paired else np.nan,
        "paired_bootstrap_ci_95_high": paired["ci_95_high"] if paired else np.nan,
        "paired_bootstrap_n_groups": paired["n_groups"] if paired else 0,
        "training_time_sec": selection_seconds + refit_seconds,
        "best_iteration": best_iteration,
        "feature_count": len(outer_columns),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
        "config_path": str(config_path),
        "comments": "Outer fold not used for selecting iteration count.",
    }])
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "fold": fold,
        "inner_day": inner_day,
        "best_iteration": best_iteration,
        "outer_ndcg_at_10": metric_value,
        "paired_champion": paired,
        "selection_time_sec": round(selection_seconds, 2),
        "refit_time_sec": round(refit_seconds, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
