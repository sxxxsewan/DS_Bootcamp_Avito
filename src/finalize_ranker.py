from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments_v2"))
from feature_engineering import (  # noqa: E402
    add_duplicate_features,
    add_group_relative_features,
    add_text_features,
)

sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    DATA_DIR,
    SEED,
    append_experiment_results,
    base_feature_columns,
    build_features,
)

V2 = ROOT / "experiments_v2"
MODEL_DIR = V2 / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a v2 full-data ranker from three matching temporal-fold runs."
    )
    parser.add_argument(
        "--experiment-family",
        required=True,
        help="Common experiment_id prefix for the three saved temporal fold runs.",
    )
    parser.add_argument("--thread-count", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    results_path = V2 / "experiment_results.csv"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing experiment results: {results_path}")
    results = pd.read_csv(results_path)
    selected = results.loc[
        results["experiment_id"].astype(str).str.startswith(args.experiment_family)
        & results["validation_scheme"].isin(
            ["temporal_fold_1", "temporal_fold_2", "temporal_fold_3"]
        )
    ].copy()
    expected_folds = {"temporal_fold_1", "temporal_fold_2", "temporal_fold_3"}
    if set(selected["validation_scheme"]) != expected_folds:
        raise ValueError(
            "Finalization requires one saved experiment for each of the three temporal folds"
        )
    if selected["validation_scheme"].duplicated().any():
        raise ValueError("Experiment family contains duplicate temporal folds")
    configs = []
    for _, row in selected.iterrows():
        config_path = Path(row["config_path"])
        if not config_path.exists():
            raise FileNotFoundError(f"Missing fold config: {config_path}")
        configs.append(json.loads(config_path.read_text()))
    config = configs[0]
    comparable_keys = (
        "feature_set", "training_uses_positive_queries_only", "training_relevance",
        "drop_day", "objective_mode", "features", "parameters",
    )
    for other in configs[1:]:
        if any(other[key] != config[key] for key in comparable_keys):
            raise ValueError("Fold configurations differ; cannot select a stable iteration count")
    iterations = int(statistics.median(
        int(item["best_iteration"]) for item in configs
    ))
    if iterations < 1:
        raise ValueError("Invalid median best_iteration")

    model_path = MODEL_DIR / "catboost_ranker_v2_final.cbm"
    submission_path = V2 / "submission_v2.csv"
    packed_path = V2 / "submission_v2-top10.txt"
    final_config_path = V2 / "configs" / "final_model_v2.json"
    for path in (model_path, submission_path, packed_path, final_config_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"item_id": "string"})
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"item_id": "string"})
    if config["training_uses_positive_queries_only"]:
        group_relevance = train.groupby("search_id")["target"].sum()
        retained = group_relevance[group_relevance > 0].index
        fit = train.loc[train["search_id"].isin(retained)].copy()
    else:
        fit = train

    feature_set = config["feature_set"]
    train_features = build_features(fit, fit)
    test_features = build_features(test, fit)
    if feature_set in {"char_bm25", "all"}:
        train_features = add_text_features(train_features, fit)
        test_features = add_text_features(test_features, fit)
    if feature_set in {"duplicates", "all"}:
        train_features = add_duplicate_features(train_features)
        test_features = add_duplicate_features(test_features)
    if feature_set in {"group_relative", "all"}:
        candidates = [
            column for column in base_feature_columns(train_features)
            if column in {
                "pctr", "price", "item_age_days", "user_item_views_7d",
                "common_token_count", "query_token_coverage", "token_jaccard",
                "idf_weighted_token_overlap", "bm25", "char_3gram_jaccard",
            } or column.startswith("user_")
        ]
        train_features = add_group_relative_features(train_features, candidates)
        test_features = add_group_relative_features(test_features, candidates)
    features = list(config["features"])
    if config["drop_day"]:
        features = [column for column in features if column != "day"]
    missing = (set(features) - set(train_features)) | (set(features) - set(test_features))
    if missing:
        raise ValueError(f"Full-data feature build does not match fold configs: {sorted(missing)}")

    training = fit.sort_values("search_id", kind="stable")
    training_features = train_features.loc[training.index]
    relevance = config["training_relevance"]
    if relevance == "original":
        labels = training["target"].to_numpy()
    elif relevance == "graded2":
        labels = training["target"].map({0: 0, 1: 1, 3: 2}).to_numpy()
    else:
        labels = training["target"].map({0: 0, 1: 1, 3: 5}).to_numpy()
    objective = (
        "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"
        if config["objective_mode"] == "ndcg"
        else "YetiRank"
    )
    parameters = dict(config["parameters"])
    parameters.pop("early_stopping_rounds", None)
    parameters.pop("use_best_model", None)
    parameters.pop("eval_metric", None)
    parameters.update({
        "iterations": iterations,
        "loss_function": objective,
        "random_seed": SEED,
        "thread_count": args.thread_count,
        "allow_writing_files": False,
        "verbose": 100,
    })
    pool = Pool(
        training_features[features],
        label=labels,
        group_id=training_features["search_id"].to_numpy(),
    )
    ranker = CatBoostRanker(**parameters)
    training_started = time.perf_counter()
    ranker.fit(pool)
    training_seconds = time.perf_counter() - training_started
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ranker.save_model(str(model_path))
    test_scores = ranker.predict(test_features[features])

    keys = ["search_id", "item_id"]
    sample = pd.read_csv(
        DATA_DIR / "sample_submission.csv",
        dtype={"search_id": "string", "item_id": "string"},
        keep_default_na=False,
    )
    scored = test[keys].copy()
    scored["search_id"] = scored["search_id"].astype("string")
    scored["item_id"] = scored["item_id"].astype("string")
    scored["score"] = test_scores
    sample_keys = sample[keys].copy()
    if sample_keys.duplicated(keys).any() or scored.duplicated(keys).any():
        raise ValueError("Duplicate search_id/item_id keys in sample or test")
    if set(map(tuple, sample_keys.to_numpy())) != set(map(tuple, scored[keys].to_numpy())):
        raise ValueError("Sample submission keys do not exactly match the test keys")
    submission = sample_keys.merge(
        scored, on=keys, how="left", validate="one_to_one", sort=False
    )
    if submission["score"].isna().any() or not np.isfinite(submission["score"]).all():
        raise ValueError("Submission contains missing or non-finite scores")
    submission.to_csv(submission_path, index=False, mode="x")
    subprocess.run(
        [
            sys.executable,
            str(DATA_DIR / "pack_submission.py"),
            str(submission_path),
            "--candidates",
            str(DATA_DIR / "test.csv"),
            "--output",
            str(packed_path),
        ],
        check=True,
    )
    final_config = {
        "experiment_family": args.experiment_family,
        "source_fold_configs": [item["experiment_id"] for item in configs],
        "iterations": iterations,
        "features": features,
        "parameters": parameters,
        "training_rows": len(training),
        "training_groups": int(training["search_id"].nunique()),
        "training_time_sec": training_seconds,
        "model_path": str(model_path),
        "submission_path": str(submission_path),
        "packed_submission_path": str(packed_path),
    }
    with final_config_path.open("x", encoding="utf-8") as output:
        json.dump(final_config, output, ensure_ascii=False, indent=2)
    append_experiment_results(V2 / "experiment_results.csv", [{
        "experiment_id": "catboost_ranker_v2_final",
        "name": "Final CatBoostRanker v2",
        "architecture": "CatBoostRanker",
        "feature_set": config["feature_set"],
        "parameters": json.dumps(parameters, ensure_ascii=False),
        "validation_scheme": "full_train",
        "NDCG@10": np.nan,
        "delta_vs_champion": np.nan,
        "training_time_sec": training_seconds,
        "best_iteration": iterations,
        "feature_count": len(features),
        "model_path": str(model_path),
        "prediction_path": str(submission_path),
        "config_path": str(final_config_path),
        "comments": "Full-data refit; no validation score is reported",
    }])
    print(json.dumps({
        "experiment_family": args.experiment_family,
        "median_best_iteration": iterations,
        "model": str(model_path),
        "submission": str(submission_path),
        "packed_submission": str(packed_path),
        "rows": len(submission),
    }, indent=2))


if __name__ == "__main__":
    main()
