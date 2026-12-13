from __future__ import annotations

import argparse
import itertools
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
FOLDS = ("temporal_fold_1", "temporal_fold_2", "temporal_fold_3")
CHAMPION_FILE = {
    "temporal_fold_2": "cb_rank_D_temporal_fold_1.csv.gz",
    "temporal_fold_3": "cb_rank_D_temporal_fold_2.csv.gz",
}


def parse_combo(value: str) -> tuple[str, ...]:
    members = tuple(part.strip() for part in value.split(",") if part.strip())
    if len(members) < 2 or len(set(members)) != len(members):
        raise ValueError(f"Invalid ensemble combination: {value}")
    return members


def normalize(frame: pd.DataFrame, column: str, mode: str) -> np.ndarray:
    if mode == "raw":
        return frame[column].to_numpy(dtype=np.float64)
    if mode == "rank":
        return frame.groupby("search_id", sort=False)[column].rank(
            method="average", pct=True
        ).to_numpy(dtype=np.float64)
    group = frame.groupby("search_id", sort=False)[column]
    means = group.transform("mean")
    stds = group.transform("std").fillna(0).replace(0, 1)
    return ((frame[column] - means) / stds).to_numpy(dtype=np.float64)


def weights_for(n: int) -> list[tuple[float, ...]]:
    possibilities = [np.arange(0.0, 1.01, 0.1)] * n
    return [
        tuple(float(value) for value in weights)
        for weights in itertools.product(*possibilities)
        if abs(sum(weights) - 1.0) < 1e-8
    ]


def load_joined(families: tuple[str, ...], fold: str) -> pd.DataFrame:
    result: pd.DataFrame | None = None
    for family in families:
        path = V3 / "validation_predictions" / f"{family}_{fold}.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing ensemble input: {path}")
        model = pd.read_csv(
            path, dtype={"search_id": "string", "item_id": "string"}
        )
        current = model[["search_id", "item_id", "target", "score"]].rename(
            columns={"score": family}
        )
        if result is None:
            result = current
            continue
        result = result.merge(
            current,
            on=["search_id", "item_id"],
            how="outer",
            suffixes=("", "_other"),
            validate="one_to_one",
            indicator=True,
        )
        if not result["_merge"].eq("both").all():
            raise ValueError(f"OOF keys differ in fold {fold}")
        if (result["target"] != result["target_other"]).any():
            raise ValueError(f"Targets differ in fold {fold}")
        result = result.drop(columns=["target_other", "_merge"])
    assert result is not None
    return result


def fit_weights(
    train: pd.DataFrame, families: tuple[str, ...], mode: str
) -> tuple[tuple[float, ...], float]:
    normalized = {
        family: normalize(train, family, mode) for family in families
    }
    best_metric = -np.inf
    best_weights: tuple[float, ...] | None = None
    for candidate in weights_for(len(families)):
        scores = sum(
            weight * normalized[family]
            for weight, family in zip(candidate, families)
        )
        metric = ndcg_at_k(train, scores)
        if metric > best_metric + 1e-12:
            best_metric, best_weights = metric, candidate
    if best_weights is None:
        raise RuntimeError("No valid simplex weights were generated")
    return best_weights, float(best_metric)


def champion_delta(
    frame: pd.DataFrame, scores: np.ndarray, fold: str
) -> dict[str, float] | None:
    champion_path = ROOT / "validation_predictions" / CHAMPION_FILE.get(fold, "")
    if fold not in CHAMPION_FILE or not champion_path.exists():
        return None
    champion = pd.read_csv(
        champion_path, dtype={"search_id": "string", "item_id": "string"}
    )
    joined = frame[["search_id", "item_id", "target"]].copy()
    joined["score_v3"] = scores
    joined = joined.merge(
        champion[["search_id", "item_id", "score"]].rename(
            columns={"score": "score_champion"}
        ),
        on=["search_id", "item_id"],
        how="left",
        validate="one_to_one",
    )
    if joined["score_champion"].isna().any():
        raise ValueError(f"Champion predictions don't align to {fold}")
    return paired_bootstrap(
        ndcg_per_group(joined, joined["score_champion"].to_numpy()),
        ndcg_per_group(joined, joined["score_v3"].to_numpy()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select blend weights only on earlier validation folds."
    )
    parser.add_argument(
        "--combination",
        action="append",
        required=True,
        help="Comma-separated prediction families, repeated for each blend.",
    )
    args = parser.parse_args()
    combinations = [parse_combo(value) for value in args.combination]
    records: list[dict] = []
    for families in combinations:
        fold_frames = {fold: load_joined(families, fold) for fold in FOLDS}
        for mode in ("raw", "zscore", "rank"):
            for fold_index in (1, 2):
                held_fold = FOLDS[fold_index]
                prior = [fold_frames[fold] for fold in FOLDS[:fold_index]]
                train = pd.concat(prior, ignore_index=True)
                held = fold_frames[held_fold]
                selected_weights, training_ndcg = fit_weights(
                    train, families, mode
                )
                held_normalized = {
                    family: normalize(held, family, mode) for family in families
                }
                scores = sum(
                    weight * held_normalized[family]
                    for weight, family in zip(selected_weights, families)
                )
                metric = ndcg_at_k(held, scores)
                comparison = champion_delta(held, scores, held_fold)
                exp_id = (
                    "blend_"
                    + "_".join(families)
                    + f"_{mode}_{held_fold}"
                )
                pred_path = V3 / "validation_predictions" / f"{exp_id}.csv.gz"
                if pred_path.exists():
                    raise FileExistsError(f"Refusing to overwrite {pred_path}")
                prediction = held[["search_id", "item_id", "target"]].copy()
                prediction["score"] = scores
                prediction.to_csv(
                    pred_path, index=False, compression="gzip", mode="x"
                )
                record = {
                    "experiment_id": exp_id,
                    "hypothesis": f"Past-fold blend improves {','.join(families)} on {held_fold}.",
                    "architecture": "Temporal OOF blend",
                    "feature_set": "D",
                    "parameters": (
                        f'{{"normalization":"{mode}","weights":'
                        f'{dict(zip(families, selected_weights))},'
                        f'"past_folds":"{",".join(FOLDS[:fold_index])}"}}'
                    ),
                    "validation_scheme": held_fold,
                    "NDCG@10": metric,
                    "weight_selection_NDCG@10": training_ndcg,
                    "delta_vs_champion": (
                        comparison["mean_difference"] if comparison else np.nan
                    ),
                    "paired_bootstrap_se": (
                        comparison["standard_error"] if comparison else np.nan
                    ),
                    "paired_bootstrap_ci_95_low": (
                        comparison["ci_95_low"] if comparison else np.nan
                    ),
                    "paired_bootstrap_ci_95_high": (
                        comparison["ci_95_high"] if comparison else np.nan
                    ),
                    "paired_bootstrap_n_groups": (
                        comparison["n_groups"] if comparison else 0
                    ),
                    "training_time_sec": 0.0,
                    "best_iteration": np.nan,
                    "feature_count": np.nan,
                    "model_path": "",
                    "prediction_path": str(pred_path),
                    "comments": "Weights trained on earlier folds only.",
                }
                records.append(record)
                print(
                    f"{exp_id}: NDCG={metric:.6f}; weights={dict(zip(families, selected_weights))}; "
                    f"paired={comparison}"
                )
    append_experiment_results(V3 / "experiment_results.csv", records)


if __name__ == "__main__":
    main()
