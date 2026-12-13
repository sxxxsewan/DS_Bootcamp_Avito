from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    append_experiment_results,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)

from experiments_v3.feature_engineering import apply_stale_history_proxy  # noqa: E402
from experiments_v3.train_ranker import build_feature_pair  # noqa: E402

V3 = ROOT / "experiments_v3"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen recency snapshots at 0-96h delay without touching labels."
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--fold", default="temporal_fold_3", choices=[
        "temporal_fold_1", "temporal_fold_2", "temporal_fold_3"
    ])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--feature-set", default="D", choices=[
        "D", "char_ngrams", "bm25", "group_relative_text", "all_text"
    ])
    parser.add_argument("--text-variant", default="normalized", choices=["normalized", "raw"])
    args = parser.parse_args()
    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)[args.fold]
    train, valid = data.iloc[train_idx].copy(), data.iloc[valid_idx].copy()
    _, valid_features, features = build_feature_pair(
        train, valid, train, args.feature_set, args.text_variant
    )
    model = CatBoostRanker()
    model.load_model(args.model_path)
    if model.feature_names_ != features:
        raise ValueError("Stale evaluation feature list differs from model signature")

    scores_by_delay: dict[int, np.ndarray] = {}
    records = []
    baseline_per_group: pd.Series | None = None
    for delay in (0, 24, 48, 72, 96):
        prediction_path = (
            V3 / "validation_predictions"
            / f"{args.experiment_id}_{delay}h_{args.fold}.csv.gz"
        )
        config_path = V3 / "configs" / f"{args.experiment_id}_{delay}h_{args.fold}.json"
        if prediction_path.exists() or config_path.exists():
            raise FileExistsError(f"Refusing to overwrite stale-input result for {delay}h")
        stale = apply_stale_history_proxy(valid_features, delay)
        order = stale.sort_values("search_id", kind="stable").index
        sorted_scores = model.predict(stale.loc[order, features])
        scores = pd.Series(sorted_scores, index=order).reindex(valid.index).to_numpy()
        scores_by_delay[delay] = scores
        per_group = ndcg_per_group(valid, scores)
        ndcg = float(per_group.dropna().mean())
        if delay == 0:
            baseline_per_group = per_group
            comparison = {
                "n_groups": int(per_group.notna().sum()),
                "mean_difference": 0.0,
                "standard_error": 0.0,
                "ci_95_low": 0.0,
                "ci_95_high": 0.0,
            }
        else:
            assert baseline_per_group is not None
            comparison = paired_bootstrap(baseline_per_group, per_group)
        prediction = valid[["search_id", "item_id", "target"]].copy()
        prediction["score"] = scores
        prediction["ndcg"] = prediction["search_id"].map(per_group)
        prediction.to_csv(
            prediction_path, index=False, compression="gzip", mode="x"
        )
        config = {
            "experiment_id": f"{args.experiment_id}_{delay}h",
            "fold": args.fold,
            "delay_hours": delay,
            "model_path": args.model_path,
            "feature_set": args.feature_set,
            "stale_simulation_approximate": True,
            "only_recency_features_shifted": True,
            "counts_shares_median_prices_and_target_unchanged": True,
            "reason": "No raw event timestamps or window membership is available in data/README.md.",
            "ndcg_at_10": ndcg,
            "delta_vs_model_0h": comparison["mean_difference"],
            "paired_bootstrap_ci_95_low": comparison["ci_95_low"],
            "paired_bootstrap_ci_95_high": comparison["ci_95_high"],
            "prediction_path": str(prediction_path),
        }
        with config_path.open("x", encoding="utf-8") as output:
            json.dump(config, output, ensure_ascii=False, indent=2)
        records.append({
            "experiment_id": f"{args.experiment_id}_{delay}h",
            "hypothesis": "Recency aging in frozen history may affect prediction quality.",
            "architecture": "CatBoostRanker stale-input evaluation",
            "feature_set": args.feature_set,
            "parameters": json.dumps({"delay_hours": delay}),
            "validation_scheme": f"{args.fold}_stale_proxy",
            "NDCG@10": ndcg,
            "delta_vs_champion": np.nan,
            "delta_vs_model_0h": comparison["mean_difference"],
            "paired_bootstrap_se": comparison["standard_error"],
            "paired_bootstrap_ci_95_low": comparison["ci_95_low"],
            "paired_bootstrap_ci_95_high": comparison["ci_95_high"],
            "paired_bootstrap_n_groups": comparison["n_groups"],
            "training_time_sec": 0.0,
            "best_iteration": np.nan,
            "feature_count": len(features),
            "model_path": args.model_path,
            "prediction_path": str(prediction_path),
            "config_path": str(config_path),
            "comments": "Approximate recency-only shift; counts and labels unchanged.",
        })
        print(
            f"{delay:>3}h: NDCG={ndcg:.6f}; delta vs 0h={comparison['mean_difference']:+.6f}; "
            f"CI=[{comparison['ci_95_low']:+.6f},{comparison['ci_95_high']:+.6f}]"
        )
    append_experiment_results(V3 / "experiment_results.csv", records)


if __name__ == "__main__":
    main()
