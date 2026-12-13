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
    base_feature_columns,
    build_features,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)

from experiments_v3.feature_engineering import (  # noqa: E402
    TEXT_FEATURES,
    add_group_relative_features,
    text_feature_frame,
)

V3 = ROOT / "experiments_v3"
FOLD_TO_CHAMPION = {
    "temporal_fold_2": "temporal_fold_1",
    "temporal_fold_3": "temporal_fold_2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one isolated V3 CatBoostRanker.")
    parser.add_argument("--fold", required=True, choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3", "group_holdout"
    ])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--feature-set", choices=[
        "D", "char_ngrams", "bm25", "group_relative_text", "all_text"
    ], default="D")
    parser.add_argument("--text-variant", choices=["normalized", "raw"], default="normalized")
    parser.add_argument("--stopping", choices=["early", "fixed"], default="early")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--random-seed", type=int, default=SEED)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--delay-hours", type=int, choices=[0, 24, 48, 72, 96], default=0)
    parser.add_argument("--augment-stale-training", action="store_true")
    return parser.parse_args()


def build_feature_pair(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    fit: pd.DataFrame,
    feature_set: str,
    text_variant: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_features = build_features(train, fit)
    valid_features = build_features(valid, fit)
    base_features = base_feature_columns(train_features)
    text_features: list[str] = []
    if feature_set != "D":
        normalized = text_variant == "normalized"
        suffix = "_norm" if normalized else "_raw"
        train_text = text_feature_frame(
            train["query"], train["title"], fit, normalized=normalized, suffix=suffix
        )
        valid_text = text_feature_frame(
            valid["query"], valid["title"], fit, normalized=normalized, suffix=suffix
        )
        train_features = pd.concat([train_features, train_text], axis=1)
        valid_features = pd.concat([valid_features, valid_text], axis=1)
        all_text = [name + suffix for name in TEXT_FEATURES]
        if feature_set == "char_ngrams":
            text_features = [
                f"char_3gram_jaccard{suffix}",
                f"char_4gram_jaccard{suffix}",
            ]
        elif feature_set == "bm25":
            text_features = [f"bm25{suffix}"]
        else:
            text_features = all_text

        if feature_set == "group_relative_text":
            relative_columns = [
                *all_text,
                *[
                    column for column in base_features
                    if column == "item_age_days"
                    or column == "user_item_views_7d"
                    or column.startswith("user_")
                ],
            ]
            train_features = add_group_relative_features(
                train_features, relative_columns
            )
            valid_features = add_group_relative_features(
                valid_features, relative_columns
            )
            generated = [
                f"{column}_{suffix_name}"
                for column in relative_columns
                for suffix_name in (
                    "rank_desc",
                    "percentile",
                    "deviation_mean",
                    "deviation_max",
                )
            ]
            text_features = all_text + [
                column for column in generated
                if column in train_features.columns
            ]
    features = base_features + text_features
    if len(features) != len(set(features)):
        raise ValueError("Duplicate feature names in selected feature set")
    missing_valid = set(features) - set(valid_features.columns)
    if missing_valid:
        raise ValueError(f"Missing validation features: {sorted(missing_valid)}")
    return train_features, valid_features, features


def apply_delay(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    if hours == 0:
        return frame
    from experiments_v3.feature_engineering import apply_stale_history_proxy
    return apply_stale_history_proxy(frame, hours)


def compare_champion(
    valid: pd.DataFrame, scores: np.ndarray, fold: str
) -> dict[str, float] | None:
    champion_fold = FOLD_TO_CHAMPION.get(fold)
    if champion_fold is None:
        return None
    path = ROOT / "validation_predictions" / f"cb_rank_D_{champion_fold}.csv.gz"
    champion = pd.read_csv(
        path, dtype={"search_id": "string", "item_id": "string"}
    )
    scored = valid[["search_id", "item_id", "target"]].copy()
    scored["search_id"] = scored["search_id"].astype("string")
    scored["item_id"] = scored["item_id"].astype("string")
    scored["score_v3"] = scores
    joined = scored.merge(
        champion[["search_id", "item_id", "score"]].rename(
            columns={"score": "score_champion"}
        ),
        on=["search_id", "item_id"],
        how="left",
        validate="one_to_one",
    )
    if joined["score_champion"].isna().any() or len(joined) != len(valid):
        raise ValueError("Champion and V3 validation pairs are not identical")
    return paired_bootstrap(
        ndcg_per_group(joined, joined["score_champion"].to_numpy()),
        ndcg_per_group(joined, joined["score_v3"].to_numpy()),
    )


def main() -> None:
    args = parse_args()
    if args.thread_count > 4:
        raise ValueError("Thread count is capped at 4")
    if args.stopping == "fixed" and not 400 <= args.iterations <= 700:
        raise ValueError("Fixed-iteration runs must use 400-700 trees")
    if args.stopping == "early" and args.iterations < 200:
        raise ValueError("Early-stopping ceiling must be at least 200")
    model_path = V3 / "models" / f"{args.experiment_id}.cbm"
    prediction_path = (
        V3 / "validation_predictions"
        / f"{args.experiment_id}_{args.fold}.csv.gz"
    )
    config_path = V3 / "configs" / f"{args.experiment_id}_{args.fold}.json"
    for path in (model_path, prediction_path, config_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)[args.fold]
    train = data.iloc[train_idx].copy()
    valid = data.iloc[valid_idx].copy()
    if train["search_id"].isin(valid["search_id"]).any():
        raise ValueError("search_id overlaps the train and validation folds")
    train_features, valid_features, features = build_feature_pair(
        train, valid, train, args.feature_set, args.text_variant
    )
    if args.augment_stale_training and args.feature_set != "D":
        raise ValueError("Stale training augmentation is currently limited to D features")
    if args.augment_stale_training and args.stopping != "fixed":
        raise ValueError(
            "Stale augmentation uses a preselected fixed tree count, not outer-fold early stopping"
        )
    valid_features = apply_delay(valid_features, args.delay_hours)

    train_order = train_features.sort_values("search_id", kind="stable").index
    valid_order = valid_features.sort_values("search_id", kind="stable").index
    train_sorted = train_features.loc[train_order]
    valid_sorted = valid_features.loc[valid_order]
    train_rows = train.loc[train_order]
    valid_rows = valid.loc[valid_order]
    metric = "NDCG:top=10;type=Base;denominator=LogPosition"
    parameters = {
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "depth": args.depth,
        "l2_leaf_reg": args.l2_leaf_reg,
        "loss_function": "YetiRank",
        "eval_metric": metric if args.stopping == "early" else None,
        "early_stopping_rounds": 100 if args.stopping == "early" else None,
        "use_best_model": args.stopping == "early",
        "random_seed": args.random_seed,
        "thread_count": args.thread_count,
        "allow_writing_files": False,
        "verbose": 100,
    }
    params_for_model = {
        key: value for key, value in parameters.items() if value is not None
    }
    x_train = train_sorted[features]
    y_train = train_rows["target"].to_numpy()
    group_ids = train_sorted["search_id"].to_numpy()
    augmentation_delays: list[int] = []
    if args.augment_stale_training:
        unique_groups = pd.unique(train_sorted["search_id"])
        rng = np.random.default_rng(args.random_seed)
        delay_by_group = pd.Series(
            rng.choice([24, 48, 72, 96], size=len(unique_groups)),
            index=unique_groups,
        )
        row_delay = train_sorted["search_id"].map(delay_by_group).to_numpy()
        augmented = train_sorted[features].copy()
        if "user_item_hours_since_view" in augmented:
            augmented["user_item_hours_since_view"] += row_delay
            augmented["has_recent_item_view"] = (
                augmented["user_item_hours_since_view"].notna().astype("int8")
            )
            augmented["log1p_item_hours_since_view"] = np.log1p(
                augmented["user_item_hours_since_view"].fillna(-1).clip(lower=0)
            )
        if "user_logcat_hours_since_view" in augmented:
            augmented["user_logcat_hours_since_view"] += row_delay
            augmented["log1p_logcat_hours_since_view"] = np.log1p(
                augmented["user_logcat_hours_since_view"].fillna(-1).clip(lower=0)
            )
        factorized_groups, _ = pd.factorize(
            train_sorted["search_id"], sort=True
        )
        group_count = int(factorized_groups.max()) + 1
        group_ids = np.concatenate(
            [factorized_groups, factorized_groups + group_count]
        )
        x_train = pd.concat([train_sorted[features], augmented], ignore_index=True)
        y_train = np.concatenate([y_train, y_train])
        augmentation_delays = [int(value) for value in (24, 48, 72, 96)]
    train_pool = Pool(
        x_train,
        label=y_train,
        group_id=group_ids,
    )
    ranker = CatBoostRanker(**params_for_model)
    start = time.perf_counter()
    if args.stopping == "early":
        valid_pool = Pool(
            valid_sorted[features],
            label=valid_rows["target"].to_numpy(),
            group_id=valid_sorted["search_id"].to_numpy(),
        )
        ranker.fit(
            train_pool,
            eval_set=valid_pool,
            early_stopping_rounds=100,
            use_best_model=True,
        )
    else:
        ranker.fit(train_pool)
    elapsed = time.perf_counter() - start

    sorted_scores = ranker.predict(valid_sorted[features])
    scores = pd.Series(sorted_scores, index=valid_order).reindex(valid.index).to_numpy()
    score = ndcg_at_k(valid, scores)
    per_group = ndcg_per_group(valid, scores)
    champion_stats = compare_champion(valid, scores, args.fold)

    V3.joinpath("models").mkdir(parents=True, exist_ok=True)
    V3.joinpath("validation_predictions").mkdir(parents=True, exist_ok=True)
    V3.joinpath("configs").mkdir(parents=True, exist_ok=True)
    ranker.save_model(str(model_path))
    predictions = valid[["search_id", "item_id", "target"]].copy()
    predictions["score"] = scores
    predictions["ndcg"] = predictions["search_id"].map(per_group)
    predictions.to_csv(prediction_path, index=False, compression="gzip", mode="x")
    best_iteration = (
        int(ranker.get_best_iteration()) + 1
        if args.stopping == "early" else args.iterations
    )
    hypothesis = {
        "D": "V3 CatBoost D control, compared with Champion on matching groups.",
        "char_ngrams": "Character 3/4-gram overlap adds signal beyond Champion D.",
        "bm25": "BM25 adds signal beyond Champion D.",
        "group_relative_text": "Within-search text and varying user/item relative features add signal.",
        "all_text": "Full normalized or raw text feature set adds signal beyond Champion D.",
    }[args.feature_set]
    config = {
        "experiment_id": args.experiment_id,
        "hypothesis": hypothesis,
        "fold": args.fold,
        "feature_set": args.feature_set,
        "text_variant": args.text_variant,
        "features": features,
        "parameters": parameters,
        "training_rows": len(y_train),
        "source_training_rows": len(train),
        "validation_rows": len(valid),
        "training_groups": int(len(pd.unique(group_ids))),
        "validation_groups": int(valid["search_id"].nunique()),
        "stopping": args.stopping,
        "validation_delay_hours": args.delay_hours,
        "stale_training_augmentation": args.augment_stale_training,
        "augmentation_delays_hours": augmentation_delays,
        "stale_simulation": (
            "Only last-event recency ages shifted; 7-day counts, shares, category-price aggregates and target unchanged. Approximation only."
            if args.delay_hours else None
        ),
        "best_iteration": best_iteration,
        "training_time_sec": elapsed,
        "ndcg_at_10": score,
        "champion_comparison": champion_stats,
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
    }
    with config_path.open("x", encoding="utf-8") as output:
        json.dump(config, output, ensure_ascii=False, indent=2)
    record = {
        "experiment_id": args.experiment_id,
        "hypothesis": hypothesis,
        "architecture": "CatBoostRanker",
        "feature_set": args.feature_set,
        "text_variant": args.text_variant,
        "parameters": json.dumps(parameters, ensure_ascii=False),
        "validation_scheme": args.fold,
        "NDCG@10": score,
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
        "training_time_sec": elapsed,
        "best_iteration": best_iteration,
        "feature_count": len(features),
        "model_path": str(model_path),
        "prediction_path": str(prediction_path),
        "config_path": str(config_path),
        "comments": (
            "No same-group Champion predictions available for day 2"
            if champion_stats is None else ""
        ),
    }
    append_experiment_results(V3 / "experiment_results.csv", [record])
    print(json.dumps({
        "experiment_id": args.experiment_id,
        "fold": args.fold,
        "ndcg_at_10": score,
        "best_iteration": best_iteration,
        "training_time_sec": round(elapsed, 2),
        "champion_comparison": champion_stats,
    }, indent=2))


if __name__ == "__main__":
    main()
