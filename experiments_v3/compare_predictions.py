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
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)

V3 = ROOT / "experiments_v3"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired per-search_id comparison of two saved prediction files."
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--hypothesis", required=True)
    args = parser.parse_args()
    baseline_path = Path(args.baseline)
    challenger_path = Path(args.challenger)
    baseline = pd.read_csv(
        baseline_path, dtype={"search_id": "string", "item_id": "string"}
    )
    challenger = pd.read_csv(
        challenger_path, dtype={"search_id": "string", "item_id": "string"}
    )
    keys = ["search_id", "item_id"]
    joined = baseline[keys + ["target", "score"]].rename(
        columns={"target": "target_baseline", "score": "score_baseline"}
    ).merge(
        challenger[keys + ["target", "score"]].rename(
            columns={"target": "target_challenger", "score": "score_challenger"}
        ),
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Prediction key sets do not match")
    if (joined["target_baseline"] != joined["target_challenger"]).any():
        raise ValueError("Targets differ across prediction inputs")
    paired = joined[["search_id", "item_id", "target_baseline"]].rename(
        columns={"target_baseline": "target"}
    )
    first = ndcg_per_group(paired, joined["score_baseline"].to_numpy())
    second = ndcg_per_group(paired, joined["score_challenger"].to_numpy())
    stats = paired_bootstrap(first, second, n_bootstrap=10_000)
    result = {
        "experiment_id": args.experiment_id,
        "hypothesis": args.hypothesis,
        "architecture": "Paired prediction comparison",
        "feature_set": "as specified by compared experiments",
        "parameters": "{}",
        "validation_scheme": args.fold,
        "NDCG@10": float(second.mean()),
        "baseline_NDCG@10": float(first.mean()),
        "delta_vs_champion": np.nan,
        "comparison_baseline": str(baseline_path),
        "delta_vs_comparison_baseline": stats["mean_difference"],
        "paired_bootstrap_se": stats["standard_error"],
        "paired_bootstrap_ci_95_low": stats["ci_95_low"],
        "paired_bootstrap_ci_95_high": stats["ci_95_high"],
        "paired_bootstrap_n_groups": stats["n_groups"],
        "training_time_sec": 0.0,
        "best_iteration": np.nan,
        "feature_count": np.nan,
        "model_path": "",
        "prediction_path": str(challenger_path),
        "comments": f"Paired with {baseline_path}; exact same keys. "
        f"Mean metrics: {ndcg_at_k(paired, joined['score_baseline'].to_numpy()):.6f} -> "
        f"{ndcg_at_k(paired, joined['score_challenger'].to_numpy()):.6f}",
    }
    append_experiment_results(V3 / "experiment_results.csv", [result])
    print(
        f"NDCG {result['baseline_NDCG@10']:.6f} -> {result['NDCG@10']:.6f}; "
        f"delta={stats['mean_difference']:+.6f}; "
        f"95% CI=[{stats['ci_95_low']:+.6f},{stats['ci_95_high']:+.6f}] "
        f"over {stats['n_groups']} search groups"
    )


if __name__ == "__main__":
    main()
