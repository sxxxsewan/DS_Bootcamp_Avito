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

V2 = ROOT / "experiments_v2"
FOLDS = ("temporal_fold_1", "temporal_fold_2", "temporal_fold_3")


def normalize_scores(frame: pd.DataFrame, column: str, mode: str) -> np.ndarray:
    grouped = frame.groupby("search_id", sort=False)[column]
    if mode == "raw":
        return frame[column].to_numpy(dtype=float)
    if mode == "zscore":
        mean = grouped.transform("mean")
        std = grouped.transform("std").fillna(0).replace(0, 1)
        return ((frame[column] - mean) / std).to_numpy(dtype=float)
    return (
        frame.groupby("search_id", sort=False)[column]
        .rank(method="average", pct=True)
        .to_numpy(dtype=float)
    )


def load_fold(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, dtype={"search_id": "string", "item_id": "string"}
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-fit ranker/classifier blends using only past temporal folds."
    )
    parser.add_argument("--ranker-prefix", required=True)
    parser.add_argument("--classifier-prefix", required=True)
    args = parser.parse_args()
    folds: dict[str, pd.DataFrame] = {}
    for fold in FOLDS:
        ranker_path = V2 / "validation_predictions" / f"{args.ranker_prefix}_{fold}.csv.gz"
        classifier_path = (
            V2 / "validation_predictions" / f"{args.classifier_prefix}_{fold}.csv.gz"
        )
        if not ranker_path.exists() or not classifier_path.exists():
            raise FileNotFoundError(f"Missing OOF predictions for {fold}")
        ranker, classifier = load_fold(ranker_path), load_fold(classifier_path)
        joined = ranker[["search_id", "item_id", "target", "score"]].merge(
            classifier[["search_id", "item_id", "target", "score"]].rename(
                columns={"score": "classifier_score"}
            ),
            on=["search_id", "item_id"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all() or (
            joined["target_x"] != joined["target_y"]
        ).any():
            raise ValueError(f"Prediction keys or targets do not align in {fold}")
        joined = joined.rename(
            columns={"target_x": "target", "score": "ranker_score"}
        ).drop(columns=["target_y", "_merge"])
        folds[fold] = joined

    weights = np.round(np.arange(0.0, 1.01, 0.1), 1)
    records = []
    blend_predictions: dict[str, list[pd.DataFrame]] = {
        mode: [] for mode in ("raw", "zscore", "rank")
    }
    for mode in ("raw", "zscore", "rank"):
        for held_index, held_fold in enumerate(FOLDS):
            prior_folds = FOLDS[:held_index]
            if not prior_folds:
                continue
            held = folds[held_fold]
            training = pd.concat(
                [folds[fold] for fold in prior_folds],
                ignore_index=True,
            )
            train_x = training.copy()
            hold_x = held.copy()
            train_x["_rank"] = normalize_scores(train_x, "ranker_score", mode)
            train_x["_class"] = normalize_scores(train_x, "classifier_score", mode)
            hold_x["_rank"] = normalize_scores(hold_x, "ranker_score", mode)
            hold_x["_class"] = normalize_scores(hold_x, "classifier_score", mode)
            candidates = []
            for weight in weights:
                train_score = weight * train_x["_rank"] + (1.0 - weight) * train_x["_class"]
                metric = ndcg_at_k(training, train_score.to_numpy())
                candidates.append((metric, float(weight)))
            _, best_weight = max(candidates, key=lambda result: (result[0], result[1]))
            hold_score = (
                best_weight * hold_x["_rank"]
                + (1.0 - best_weight) * hold_x["_class"]
            ).to_numpy()
            result = held[["search_id", "item_id", "target"]].copy()
            result["score"] = hold_score
            result["fold"] = held_fold
            blend_predictions[mode].append(result)
            records.append({
                "experiment_id": f"blend_{mode}_{held_fold}",
                "name": f"Ranker + classifier cross-fit blend ({mode})",
                "architecture": "OOF blend",
                "feature_set": "ranker + classifier",
                "parameters": f'{{"normalization":"{mode}","ranker_weight":{best_weight:.1f}}}',
                "validation_scheme": held_fold,
                "NDCG@10": ndcg_at_k(held, hold_score),
                "delta_vs_champion": np.nan,
                "training_time_sec": 0.0,
                "best_iteration": np.nan,
                "feature_count": np.nan,
                "model_path": "",
                "prediction_path": "",
                "comments": f"Weight selected only on earlier temporal folds: {','.join(prior_folds)}",
            })

    ranker_oof = pd.concat(
        [folds[fold][["search_id", "item_id", "target", "ranker_score"]] for fold in FOLDS],
        ignore_index=True,
    )
    ranker_metric = ndcg_per_group(ranker_oof, ranker_oof["ranker_score"].to_numpy())
    for mode, predictions in blend_predictions.items():
        oof = pd.concat(predictions, ignore_index=True)
        blend_metric = ndcg_per_group(oof, oof["score"].to_numpy())
        bootstrap = paired_bootstrap(ranker_metric, blend_metric)
        output_path = V2 / "validation_predictions" / f"blend_oof_{mode}.csv.gz"
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite {output_path}")
        oof.to_csv(output_path, index=False, compression="gzip", mode="x")
        records.append({
            "experiment_id": f"blend_oof_{mode}",
            "name": f"Cross-fit OOF blend: {mode}",
            "architecture": "OOF blend",
            "feature_set": "ranker + classifier",
            "parameters": "{}",
            "validation_scheme": "temporal_oof",
            "NDCG@10": float(blend_metric.mean()),
            "delta_vs_champion": np.nan,
            "delta_vs_ranker": bootstrap["mean_difference"],
            "paired_bootstrap_se": bootstrap["standard_error"],
            "paired_bootstrap_ci_95_low": bootstrap["ci_95_low"],
            "paired_bootstrap_ci_95_high": bootstrap["ci_95_high"],
            "paired_bootstrap_n_groups": bootstrap["n_groups"],
            "training_time_sec": 0.0,
            "best_iteration": np.nan,
            "feature_count": np.nan,
            "model_path": "",
            "prediction_path": str(output_path),
            "comments": f"Temporal OOF only on days 3-4; weights use past folds; paired delta vs ranker; 95% CI=[{bootstrap['ci_95_low']:.6f},{bootstrap['ci_95_high']:.6f}]",
        })
        print(
            f"{mode}: OOF NDCG@10={blend_metric.mean():.6f}, "
            f"paired delta={bootstrap['mean_difference']:.6f}, "
            f"95% CI=[{bootstrap['ci_95_low']:.6f}, {bootstrap['ci_95_high']:.6f}]"
        )
    append_experiment_results(V2 / "experiment_results.csv", records)


if __name__ == "__main__":
    main()
