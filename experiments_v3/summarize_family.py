from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solution import (  # noqa: E402
    append_experiment_results,
    ndcg_per_group,
    paired_bootstrap,
)

V3 = ROOT / "experiments_v3"
CHAMPION_FILE = {
    2: "cb_rank_D_temporal_fold_1.csv.gz",
    3: "cb_rank_D_temporal_fold_2.csv.gz",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize same-config temporal predictions and matched Champion CI."
    )
    parser.add_argument("--experiment-id-pattern", required=True,
                        help="Use {n} placeholder for fold number, e.g. tuned_fold{n}.")
    parser.add_argument("--summary-id", required=True)
    parser.add_argument("--hypothesis", required=True)
    args = parser.parse_args()
    fold_predictions: dict[int, pd.DataFrame] = {}
    fold_metrics: dict[int, float] = {}
    champion_parts = []
    challenger_parts = []
    for fold_number in (1, 2, 3):
        fold = f"temporal_fold_{fold_number}"
        experiment_id = args.experiment_id_pattern.format(n=fold_number)
        path = V3 / "validation_predictions" / f"{experiment_id}_{fold}.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction: {path}")
        candidate = pd.read_csv(
            path, dtype={"search_id": "string", "item_id": "string"}
        )
        fold_predictions[fold_number] = candidate
        metric = ndcg_per_group(candidate, candidate["score"].to_numpy())
        fold_metrics[fold_number] = float(metric.mean())
        if fold_number not in CHAMPION_FILE:
            continue
        champion_path = ROOT / "validation_predictions" / CHAMPION_FILE[fold_number]
        champion = pd.read_csv(
            champion_path, dtype={"search_id": "string", "item_id": "string"}
        )
        joined = candidate[["search_id", "item_id", "target", "score"]].merge(
            champion[["search_id", "item_id", "score"]].rename(
                columns={"score": "champion_score"}
            ),
            on=["search_id", "item_id"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"{fold} keys don't match Champion")
        if joined["target"].isna().any():
            raise ValueError(f"{fold} target mismatch with Champion")
        paired = joined[["search_id", "item_id", "target"]]
        champion_parts.append(
            ndcg_per_group(paired, joined["champion_score"].to_numpy())
        )
        challenger_parts.append(ndcg_per_group(paired, joined["score"].to_numpy()))
    champion_metric = pd.concat(champion_parts)
    challenger_metric = pd.concat(challenger_parts)
    comparison = paired_bootstrap(champion_metric, challenger_metric)
    row = {
        "experiment_id": args.summary_id,
        "hypothesis": args.hypothesis,
        "architecture": "Temporal fold family summary",
        "feature_set": "as specified by underlying family",
        "parameters": "{}",
        "validation_scheme": "temporal_folds_1_2_3",
        "NDCG@10": float(challenger_metric.mean()),
        "fold_1_NDCG@10": fold_metrics[1],
        "fold_2_NDCG@10": fold_metrics[2],
        "fold_3_NDCG@10": fold_metrics[3],
        "champion_NDCG@10_matched_folds_2_3": float(champion_metric.mean()),
        "delta_vs_champion": comparison["mean_difference"],
        "paired_bootstrap_se": comparison["standard_error"],
        "paired_bootstrap_ci_95_low": comparison["ci_95_low"],
        "paired_bootstrap_ci_95_high": comparison["ci_95_high"],
        "paired_bootstrap_n_groups": comparison["n_groups"],
        "training_time_sec": 0.0,
        "best_iteration": np.nan,
        "feature_count": np.nan,
        "model_path": "",
        "prediction_path": "",
        "comments": (
            "All three folds summarized. Champion paired CI uses identical validation groups "
            "on folds 2-3 only; fold 1 has no archived Champion prediction."
        ),
    }
    append_experiment_results(V3 / "experiment_results.csv", [row])
    print(row)


if __name__ == "__main__":
    main()
