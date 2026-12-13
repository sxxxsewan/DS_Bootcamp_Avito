from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    SEED,
    append_experiment_results,
    base_feature_columns,
    build_features,
    build_folds,
    ndcg_at_k,
)

V2 = ROOT / "experiments_v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one LightGBM LambdaRank experiment.")
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--truncation-level", type=int, choices=[10, 15, 20], default=10)
    parser.add_argument("--num-leaves", type=int, choices=[63, 127], default=63)
    parser.add_argument("--min-data-in-leaf", type=int, choices=[50, 200], default=50)
    parser.add_argument("--thread-count", type=int, default=4)
    args = parser.parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    model_path = V2 / "models" / f"{args.experiment_id}.txt"
    prediction_path = V2 / "validation_predictions" / f"{args.experiment_id}_{args.fold}.csv.gz"
    config_path = V2 / "configs" / f"{args.experiment_id}_{args.fold}.json"
    if model_path.exists() or prediction_path.exists() or config_path.exists():
        raise FileExistsError("Refusing to overwrite an existing LightGBM artifact")

    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)[args.fold]
    train = data.iloc[train_idx].copy()
    valid = data.iloc[valid_idx].copy()
    train_features = build_features(train, train)
    valid_features = build_features(valid, train)
    features = base_feature_columns(train_features)
    train_order = train_features.sort_values("search_id", kind="stable").index
    valid_order = valid_features.sort_values("search_id", kind="stable").index
    train_sorted = train_features.loc[train_order]
    valid_sorted = valid_features.loc[valid_order]
    train_labels = train.loc[train_order, "target"].map({0: 0, 1: 1, 3: 2}).to_numpy()
    valid_labels = valid.loc[valid_order, "target"].map({0: 0, 1: 1, 3: 2}).to_numpy()
    train_groups = train_sorted.groupby("search_id", sort=False).size().to_numpy()
    valid_groups = valid_sorted.groupby("search_id", sort=False).size().to_numpy()
    parameters = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "label_gain": [0, 1, 3],
        "lambdarank_truncation_level": args.truncation_level,
        "learning_rate": 0.05,
        "num_leaves": args.num_leaves,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "n_estimators": 3000,
        "random_state": SEED,
        "n_jobs": args.thread_count,
        "verbosity": -1,
    }
    ranker = lgb.LGBMRanker(**parameters)
    started = time.perf_counter()
    ranker.fit(
        train_sorted[features],
        train_labels,
        group=train_groups,
        eval_set=[(valid_sorted[features], valid_labels)],
        eval_group=[valid_groups],
        eval_metric="ndcg",
        callbacks=[
            lgb.early_stopping(100, verbose=False),
            lgb.log_evaluation(100),
        ],
    )
    elapsed = time.perf_counter() - started
    sorted_scores = ranker.predict(
        valid_sorted[features], num_iteration=ranker.best_iteration_
    )
    scores = pd.Series(sorted_scores, index=valid_order).reindex(valid.index).to_numpy()
    score = ndcg_at_k(valid, scores)
    V2.joinpath("models").mkdir(parents=True, exist_ok=True)
    V2.joinpath("validation_predictions").mkdir(parents=True, exist_ok=True)
    V2.joinpath("configs").mkdir(parents=True, exist_ok=True)
    ranker.booster_.save_model(str(model_path), num_iteration=ranker.best_iteration_)
    predictions = valid[["search_id", "item_id", "target"]].copy()
    predictions["score"] = scores
    predictions.to_csv(prediction_path, index=False, compression="gzip", mode="x")
    config = {
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "parameters": parameters,
        "features": features,
        "best_iteration": int(ranker.best_iteration_),
        "training_rows": len(train),
        "validation_rows": len(valid),
        "validation_ndcg_at_10": score,
        "training_time_sec": elapsed,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    with config_path.open("x", encoding="utf-8") as output:
        json.dump(config, output, ensure_ascii=False, indent=2)
    record = {
        "experiment_id": args.experiment_id,
        "name": "LightGBM LambdaRank",
        "architecture": "LightGBM LambdaRank",
        "feature_set": "D",
        "parameters": json.dumps(parameters, ensure_ascii=False),
        "validation_scheme": args.fold,
        "NDCG@10": score,
        "delta_vs_champion": np.nan,
        "training_time_sec": elapsed,
        "best_iteration": int(ranker.best_iteration_),
        "feature_count": len(features),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
        "config_path": str(config_path),
        "comments": "Compared only on matching temporal folds; gain labels [0,1,3]",
    }
    append_experiment_results(V2 / "experiment_results.csv", [record])
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "ndcg_at_10": score,
        "best_iteration": int(ranker.best_iteration_),
        "training_time_sec": elapsed,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }, indent=2))


if __name__ == "__main__":
    main()
