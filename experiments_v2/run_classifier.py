from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
)

V2 = ROOT / "experiments_v2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a temporal CatBoostClassifier score.")
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--thread-count", type=int, default=4)
    args = parser.parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    model_path = V2 / "models" / f"{args.experiment_id}.cbm"
    prediction_path = V2 / "validation_predictions" / f"{args.experiment_id}_{args.fold}.csv.gz"
    config_path = V2 / "configs" / f"{args.experiment_id}_{args.fold}.json"
    if model_path.exists() or prediction_path.exists() or config_path.exists():
        raise FileExistsError("Refusing to overwrite an existing classifier artifact")

    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)[args.fold]
    train, valid = data.iloc[train_idx].copy(), data.iloc[valid_idx].copy()
    train_features, valid_features = build_features(train, train), build_features(valid, train)
    features = base_feature_columns(train_features)
    train_order = train_features.sort_values("search_id", kind="stable").index
    valid_order = valid_features.sort_values("search_id", kind="stable").index
    params = {
        "iterations": 3000,
        "learning_rate": 0.05,
        "depth": 7,
        "l2_leaf_reg": 5.0,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "early_stopping_rounds": 100,
        "use_best_model": True,
        "random_seed": SEED,
        "thread_count": args.thread_count,
        "allow_writing_files": False,
        "verbose": 100,
    }
    model = CatBoostClassifier(**params)
    started = time.perf_counter()
    model.fit(
        train_features.loc[train_order, features],
        train.loc[train_order, "target"],
        eval_set=(
            valid_features.loc[valid_order, features],
            valid.loc[valid_order, "target"],
        ),
    )
    elapsed = time.perf_counter() - started
    probabilities = model.predict_proba(valid_features.loc[valid_order, features])
    class_index = {int(label): i for i, label in enumerate(model.classes_)}
    if 1 not in class_index or 3 not in class_index:
        raise ValueError("Expected classes 1 and 3 for P(1)+3*P(3) scoring")
    sorted_scores = probabilities[:, class_index[1]] + 3.0 * probabilities[:, class_index[3]]
    scores = pd.Series(sorted_scores, index=valid_order).reindex(valid.index).to_numpy()
    ndcg = ndcg_at_k(valid, scores)
    V2.joinpath("models").mkdir(parents=True, exist_ok=True)
    V2.joinpath("validation_predictions").mkdir(parents=True, exist_ok=True)
    V2.joinpath("configs").mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    predictions = valid[["search_id", "item_id", "target"]].copy()
    predictions["score"] = scores
    predictions.to_csv(prediction_path, index=False, compression="gzip", mode="x")
    config = {
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "parameters": params,
        "features": features,
        "best_iteration": int(model.get_best_iteration()) + 1,
        "training_rows": len(train),
        "validation_rows": len(valid),
        "validation_ndcg_at_10": ndcg,
        "training_time_sec": elapsed,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    with config_path.open("x", encoding="utf-8") as output:
        json.dump(config, output, ensure_ascii=False, indent=2)
    record = {
        "experiment_id": args.experiment_id,
        "name": "CatBoostClassifier P(1)+3P(3)",
        "architecture": "CatBoostClassifier",
        "feature_set": "D",
        "parameters": json.dumps(params, ensure_ascii=False),
        "validation_scheme": args.fold,
        "NDCG@10": ndcg,
        "delta_vs_champion": np.nan,
        "training_time_sec": elapsed,
        "best_iteration": int(model.get_best_iteration()) + 1,
        "feature_count": len(features),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
        "config_path": str(config_path),
        "comments": "Raw class score P(1)+3*P(3); original-target NDCG@10",
    }
    append_experiment_results(V2 / "experiment_results.csv", [record])
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "ndcg_at_10": ndcg,
        "best_iteration": int(model.get_best_iteration()) + 1,
        "training_time_sec": elapsed,
        "prediction_path": str(prediction_path),
    }, indent=2))


if __name__ == "__main__":
    main()
