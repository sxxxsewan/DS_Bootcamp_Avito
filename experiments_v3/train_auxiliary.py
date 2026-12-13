from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    SEED,
    append_experiment_results,
    base_feature_columns,
    build_features,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
)

V3 = ROOT / "experiments_v3"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a temporal classifier or LambdaRank with fixed iteration budget."
    )
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--model-type", required=True, choices=["classifier", "lightgbm"])
    parser.add_argument("--thread-count", type=int, default=4)
    args = parser.parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    suffix = ".cbm" if args.model_type == "classifier" else ".txt"
    model_path = V3 / "models" / f"{args.experiment_id}{suffix}"
    prediction_path = (
        V3 / "validation_predictions"
        / f"{args.experiment_id}_{args.fold}.csv.gz"
    )
    config_path = V3 / "configs" / f"{args.experiment_id}_{args.fold}.json"
    if any(path.exists() for path in (model_path, prediction_path, config_path)):
        raise FileExistsError("Refusing to overwrite an existing V3 artifact")

    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)[args.fold]
    train, valid = data.iloc[train_idx].copy(), data.iloc[valid_idx].copy()
    train_features, valid_features = build_features(train, train), build_features(valid, train)
    features = base_feature_columns(train_features)
    train_order = train_features.sort_values("search_id", kind="stable").index
    valid_order = valid_features.sort_values("search_id", kind="stable").index
    x_train = train_features.loc[train_order, features]
    x_valid = valid_features.loc[valid_order, features]
    y_train = train.loc[train_order, "target"]
    y_valid = valid.loc[valid_order, "target"]

    if args.model_type == "classifier":
        parameters = {
            "iterations": 900,
            "learning_rate": 0.05,
            "depth": 7,
            "l2_leaf_reg": 5.0,
            "loss_function": "MultiClass",
            "random_seed": SEED,
            "thread_count": args.thread_count,
            "allow_writing_files": False,
            "verbose": 100,
        }
        model = CatBoostClassifier(**parameters)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        elapsed = time.perf_counter() - start
        probabilities = model.predict_proba(x_valid)
        class_index = {int(label): i for i, label in enumerate(model.classes_)}
        if 1 not in class_index or 3 not in class_index:
            raise ValueError("Training fold is missing a target class required for scoring")
        sorted_scores = (
            probabilities[:, class_index[1]]
            + 3.0 * probabilities[:, class_index[3]]
        )
        best_iteration = 900
        architecture = "CatBoostClassifier P(1)+3P(3)"
    else:
        parameters = {
            "objective": "lambdarank",
            "metric": "None",
            "label_gain": [0, 1, 3],
            "lambdarank_truncation_level": 10,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "n_estimators": 800,
            "random_state": SEED,
            "n_jobs": args.thread_count,
            "verbosity": -1,
        }
        groups = train_features.loc[train_order].groupby(
            "search_id", sort=False
        ).size().to_numpy()
        labels = y_train.map({0: 0, 1: 1, 3: 2}).to_numpy()
        model = lgb.LGBMRanker(**parameters)
        start = time.perf_counter()
        model.fit(x_train, labels, group=groups)
        elapsed = time.perf_counter() - start
        sorted_scores = model.predict(x_valid, num_iteration=800)
        best_iteration = 800
        architecture = "LightGBM LambdaRank"

    scores = pd.Series(sorted_scores, index=valid_order).reindex(valid.index).to_numpy()
    ndcg = ndcg_at_k(valid, scores)
    V3.joinpath("models").mkdir(parents=True, exist_ok=True)
    V3.joinpath("validation_predictions").mkdir(parents=True, exist_ok=True)
    V3.joinpath("configs").mkdir(parents=True, exist_ok=True)
    if args.model_type == "classifier":
        model.save_model(str(model_path))
    else:
        model.booster_.save_model(str(model_path), num_iteration=best_iteration)
    per_group = ndcg_per_group(valid, scores)
    predictions = valid[["search_id", "item_id", "target"]].copy()
    predictions["score"] = scores
    predictions["ndcg"] = predictions["search_id"].map(per_group)
    predictions.to_csv(prediction_path, index=False, compression="gzip", mode="x")

    config = {
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "architecture": architecture,
        "parameters": parameters,
        "features": features,
        "iterations_selected_without_outer_validation": True,
        "training_rows": len(train),
        "validation_rows": len(valid),
        "best_iteration": best_iteration,
        "training_time_sec": elapsed,
        "ndcg_at_10": ndcg,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    with config_path.open("x", encoding="utf-8") as output:
        json.dump(config, output, ensure_ascii=False, indent=2)
    append_experiment_results(V3 / "experiment_results.csv", [{
        "experiment_id": args.experiment_id,
        "hypothesis": f"{architecture} contributes complementary ranking signal.",
        "architecture": architecture,
        "feature_set": "D",
        "parameters": json.dumps(parameters, ensure_ascii=False),
        "validation_scheme": args.fold,
        "NDCG@10": ndcg,
        "delta_vs_champion": np.nan,
        "paired_bootstrap_se": np.nan,
        "paired_bootstrap_ci_95_low": np.nan,
        "paired_bootstrap_ci_95_high": np.nan,
        "paired_bootstrap_n_groups": 0,
        "training_time_sec": elapsed,
        "best_iteration": best_iteration,
        "feature_count": len(features),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
        "config_path": str(config_path),
        "comments": "Fixed iterations; outer validation not used for iteration selection.",
    }])
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "ndcg_at_10": ndcg,
        "training_time_sec": round(elapsed, 2),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }, indent=2))


if __name__ == "__main__":
    main()
