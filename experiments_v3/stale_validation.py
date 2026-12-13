from __future__ import annotations

import importlib.util
import json
import sys
import time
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

V3 = ROOT / "experiments_v3"


def load_champion_builder():
    path = V3.parent / "experiments_v2" / "solution_pre_v2.py"
    spec = importlib.util.spec_from_file_location("champion_feature_builder", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load archived feature builder: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    experiment_id = "champion_stale_history_fold3"
    data = pd.read_csv(ROOT / "data" / "train.csv", dtype={"item_id": "string"})
    train_idx, valid_idx = build_folds(data)["temporal_fold_3"]
    train, valid = data.iloc[train_idx].copy(), data.iloc[valid_idx].copy()
    builder = load_champion_builder()
    train_features = builder.build_features(train, train)
    valid_features = builder.build_features(valid, train)
    features = builder.base_feature_columns(train_features)
    model_path = ROOT / "models" / "catboost_ranker_temporal_fold_2.cbm"
    model = CatBoostRanker()
    model.load_model(str(model_path))
    if list(model.feature_names_) != features:
        raise ValueError("Archived Champion feature list does not match model signature")

    original_scores = model.predict(valid_features[features])
    champion_path = ROOT / "validation_predictions" / "cb_rank_D_temporal_fold_2.csv.gz"
    champion = pd.read_csv(
        champion_path, dtype={"search_id": "string", "item_id": "string"}
    )
    scored = valid[["search_id", "item_id", "target"]].copy()
    scored["search_id"] = scored["search_id"].astype("string")
    scored["item_id"] = scored["item_id"].astype("string")
    scored["score_recreated"] = original_scores
    joined = scored.merge(
        champion[["search_id", "item_id", "score"]].rename(
            columns={"score": "score_saved"}
        ),
        on=["search_id", "item_id"],
        how="left",
        validate="one_to_one",
    )
    if joined["score_saved"].isna().any():
        raise ValueError("Saved Champion predictions don't cover validation keys")
    if not np.allclose(joined.score_recreated, joined.score_saved, rtol=0, atol=1e-10):
        raise ValueError("Recreated Champion scores differ from stored OOF predictions")

    v3_results = []
    baseline_per_group = ndcg_per_group(valid, original_scores)
    for delay_hours in (0, 24, 48, 72, 96):
        delayed = apply_stale_history_proxy(valid_features, delay_hours)
        scores = model.predict(delayed[features])
        ndcg = ndcg_at_k(valid, scores)
        per_group = ndcg_per_group(valid, scores)
        comparison = paired_bootstrap(baseline_per_group, per_group)
        exp_id = f"{experiment_id}_{delay_hours}h"
        prediction_path = V3 / "validation_predictions" / f"{exp_id}.csv.gz"
        config_path = V3 / "configs" / f"{exp_id}.json"
        for path in (prediction_path, config_path):
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}")
        prediction = valid[["search_id", "item_id", "target"]].copy()
        prediction["score"] = scores
        prediction["ndcg"] = prediction["search_id"].map(per_group)
        prediction.to_csv(
            prediction_path, index=False, compression="gzip", mode="x"
        )
        config = {
            "experiment_id": exp_id,
            "hypothesis": "Recency aging in a frozen user-history snapshot may degrade ranking.",
            "fold": "temporal_fold_3",
            "delay_hours": delay_hours,
            "features_changed": [
                "user_item_hours_since_view",
                "user_logcat_hours_since_view",
                "derived log recency fields",
            ],
            "features_unchanged": [
                "user_views_7d",
                "user_item_views_7d",
                "user_logcat_views_7d",
                "user_logcat_view_share_7d",
                "user_logcat_median_view_price_7d",
                "price_vs_user_logcat_median_7d",
                "target",
            ],
            "simulation_is_approximate": True,
            "approximation_reason": (
                "README supplies only seven-day aggregate features; raw event times and individual window membership are unavailable."
            ),
            "model_path": str(model_path),
            "prediction_path": str(prediction_path),
            "validation_ndcg_at_10": ndcg,
            "paired_delta_vs_zero_delay": comparison["mean_difference"],
            "paired_bootstrap_ci_95_low": comparison["ci_95_low"],
            "paired_bootstrap_ci_95_high": comparison["ci_95_high"],
        }
        with config_path.open("x", encoding="utf-8") as output:
            json.dump(config, output, ensure_ascii=False, indent=2)
        v3_results.append({
            "experiment_id": exp_id,
            "hypothesis": config["hypothesis"],
            "architecture": "Champion CatBoostRanker stale-input evaluation",
            "feature_set": "Champion D",
            "parameters": json.dumps({"delay_hours": delay_hours}),
            "validation_scheme": "temporal_fold_3_stale_proxy",
            "NDCG@10": ndcg,
            "delta_vs_champion": comparison["mean_difference"],
            "paired_bootstrap_se": comparison["standard_error"],
            "paired_bootstrap_ci_95_low": comparison["ci_95_low"],
            "paired_bootstrap_ci_95_high": comparison["ci_95_high"],
            "paired_bootstrap_n_groups": comparison["n_groups"],
            "training_time_sec": 0.0,
            "best_iteration": 700,
            "feature_count": len(features),
            "model_path": str(model_path),
            "prediction_path": str(prediction_path),
            "config_path": str(config_path),
            "comments": "Approximate stale recency-only simulation; counts and labels unchanged.",
        })
        print(
            f"{delay_hours:>3}h: NDCG@10={ndcg:.6f}; "
            f"delta vs 0h={comparison['mean_difference']:+.6f}; "
            f"CI=[{comparison['ci_95_low']:+.6f}, {comparison['ci_95_high']:+.6f}]"
        )
    append_experiment_results(V3 / "experiment_results.csv", v3_results)


if __name__ == "__main__":
    main()
