import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments_v2"))

from feature_engineering import add_duplicate_features, add_group_relative_features
from solution import (
    build_features,
    build_folds,
    ndcg_at_k,
    ndcg_per_group,
    paired_bootstrap,
)


class RankingMethodologyTests(unittest.TestCase):
    def test_metric_uses_string_tie_break_and_excludes_zero_idcg(self):
        frame = pd.DataFrame({
            "search_id": ["positive", "positive", "zero", "zero"],
            "item_id": ["b", "a", "z", "y"],
            "target": [3, 0, 0, 0],
        })
        scores = np.array([1.0, 1.0, 0.0, 1.0])
        per_group = ndcg_per_group(frame, scores)
        expected = 1.0 / np.log2(3.0)
        self.assertAlmostEqual(per_group.loc["positive"], expected)
        self.assertTrue(np.isnan(per_group.loc["zero"]))
        self.assertAlmostEqual(ndcg_at_k(frame, scores), expected)

    def test_temporal_folds_use_requested_days_and_disjoint_groups(self):
        frame = pd.DataFrame({
            "search_id": [f"group_{day}" for day in range(5)],
            "day": list(range(5)),
        })
        folds = build_folds(frame)
        expected = {
            "temporal_fold_1": ({0, 1}, {2}),
            "temporal_fold_2": ({0, 1, 2}, {3}),
            "temporal_fold_3": ({0, 1, 2, 3}, {4}),
        }
        for name, (train_idx, valid_idx) in folds.items():
            if name == "group_holdout":
                continue
            train_part, valid_part = frame.iloc[train_idx], frame.iloc[valid_idx]
            self.assertEqual(set(train_part["day"]), expected[name][0])
            self.assertEqual(set(valid_part["day"]), expected[name][1])
            self.assertTrue(
                set(train_part["search_id"]).isdisjoint(valid_part["search_id"])
            )

    def test_bootstrap_uses_paired_nonzero_idcg_groups(self):
        first = pd.Series({"a": 0.2, "b": 0.4, "zero": np.nan})
        second = pd.Series({"a": 0.3, "b": 0.5, "zero": np.nan})
        result = paired_bootstrap(first, second, n_bootstrap=500, seed=7)
        self.assertEqual(result["n_groups"], 2)
        self.assertAlmostEqual(result["mean_difference"], 0.1)
        self.assertLessEqual(result["ci_95_low"], result["ci_95_high"])

    def test_group_relative_and_duplicate_features(self):
        frame = pd.DataFrame({
            "search_id": [1, 1, 1],
            "item_id": ["a", "b", "c"],
            "title": ["same title", "same title", "different"],
            "price": [10.0, 8.0, 5.0],
            "pctr": [0.1, 0.2, 0.3],
        })
        relative = add_group_relative_features(frame, ["price"])
        self.assertIn("price_rank_desc", relative)
        duplicate = add_duplicate_features(frame)
        self.assertEqual(duplicate["dup_title_count_in_search"].tolist(), [2, 2, 1])
        self.assertEqual(duplicate["is_cheapest_among_duplicates"].tolist(), [0, 1, 0])

    def test_text_idf_and_common_number_features_are_available(self):
        frame = pd.DataFrame({
            "search_id": [1, 1, 2],
            "item_id": ["b", "a", "c"],
            "query": ["red 42", "red 42", "blue"],
            "title": ["42 red", "shoe", "blue 42"],
            "price": [1.0, 2.0, 3.0],
            "item_age_days": [1.0, 2.0, 3.0],
            "pctr": [0.1, 0.2, 0.3],
            "user_item_hours_since_view": [np.nan, 2.0, 3.0],
            "user_logcat_hours_since_view": [1.0, 2.0, 3.0],
            "user_views_7d": [0.0, 0.0, 1.0],
            "user_item_views_7d": [0.0, 0.0, 0.0],
            "price_vs_user_logcat_median_7d": [0.0, 0.0, 1.0],
            "day": [0, 0, 1],
            "target": [0, 1, 3],
        })
        features = build_features(frame, frame)
        self.assertEqual(features["has_common_number"].tolist(), [1.0, 0.0, 0.0])
        self.assertGreater(features.loc[0, "idf_weighted_token_overlap"], 0.0)
        self.assertIn("title_idf_sum", features)


if __name__ == "__main__":
    unittest.main()
