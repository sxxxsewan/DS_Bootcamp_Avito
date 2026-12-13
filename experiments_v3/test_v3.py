import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments_v3"))
sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import apply_stale_history_proxy, text_feature_frame
from solution import build_folds, ndcg_at_k, ndcg_per_group, paired_bootstrap


class V3Tests(unittest.TestCase):
    def test_exact_metric_contract(self):
        frame = pd.DataFrame({
            "search_id": ["positive", "positive", "zero", "zero"],
            "item_id": ["b", "a", "z", "y"],
            "target": [3, 0, 0, 0],
        })
        scores = np.array([0.5, 0.5, 0.0, 1.0])
        values = ndcg_per_group(frame, scores)
        expected = 1.0 / np.log2(3.0)
        self.assertAlmostEqual(values.loc["positive"], expected)
        self.assertTrue(np.isnan(values.loc["zero"]))
        self.assertAlmostEqual(ndcg_at_k(frame, scores), expected)

    def test_temporal_folds_are_exact_and_disjoint(self):
        frame = pd.DataFrame({
            "search_id": [f"q{day}" for day in range(5)],
            "day": list(range(5)),
        })
        expected = {
            "temporal_fold_1": ({0, 1}, {2}),
            "temporal_fold_2": ({0, 1, 2}, {3}),
            "temporal_fold_3": ({0, 1, 2, 3}, {4}),
        }
        for name, (train_idx, valid_idx) in build_folds(frame).items():
            if name == "group_holdout":
                continue
            train, valid = frame.iloc[train_idx], frame.iloc[valid_idx]
            self.assertEqual(set(train.day), expected[name][0])
            self.assertEqual(set(valid.day), expected[name][1])
            self.assertTrue(set(train.search_id).isdisjoint(valid.search_id))

    def test_stale_proxy_only_ages_last_event_fields(self):
        frame = pd.DataFrame({
            "user_item_hours_since_view": [0.0, np.nan],
            "user_logcat_hours_since_view": [12.0, 36.0],
            "user_views_7d": [8, 3],
            "user_item_views_7d": [2, 0],
            "user_logcat_views_7d": [5, 2],
            "user_logcat_view_share_7d": [0.6, 0.67],
            "user_logcat_median_view_price_7d": [20.0, 40.0],
            "price_vs_user_logcat_median_7d": [0.1, -0.2],
            "has_recent_item_view": [1, 0],
            "log1p_item_hours_since_view": [0.0, 0.0],
            "log1p_logcat_hours_since_view": [np.log1p(12), np.log1p(36)],
        })
        stale = apply_stale_history_proxy(frame, 48)
        self.assertEqual(stale.user_item_hours_since_view.iloc[0], 48.0)
        self.assertTrue(np.isnan(stale.user_item_hours_since_view.iloc[1]))
        for column in (
            "user_views_7d",
            "user_item_views_7d",
            "user_logcat_views_7d",
            "user_logcat_view_share_7d",
            "user_logcat_median_view_price_7d",
            "price_vs_user_logcat_median_7d",
        ):
            np.testing.assert_array_equal(stale[column], frame[column])
        self.assertEqual(stale.log1p_item_hours_since_view.iloc[0], np.log1p(48))

    def test_text_statistics_fit_training_only_and_raw_is_distinct(self):
        fit = pd.DataFrame({
            "query": ["red Shoe", "blue boot"],
            "title": ["red shoe", "blue boot"],
        })
        query = pd.Series(["red Shoe", "red Shoe"], index=[0, 1])
        title = pd.Series(["red shoe", "RED  shoe"], index=[0, 1])
        normalized = text_feature_frame(query, title, fit, normalized=True, suffix="_n")
        raw = text_feature_frame(query, title, fit, normalized=False, suffix="_r")
        self.assertEqual(normalized.char_3gram_jaccard_n.iloc[0], 1.0)
        self.assertLess(raw.char_3gram_jaccard_r.iloc[0], 1.0)
        self.assertNotEqual(
            normalized.query_title_idf_overlap_n.iloc[0],
            raw.query_title_idf_overlap_r.iloc[0],
        )

    def test_paired_bootstrap_omits_zero_idcg(self):
        first = pd.Series({"a": 0.2, "b": 0.4, "zero": np.nan})
        second = pd.Series({"a": 0.3, "b": 0.5, "zero": np.nan})
        result = paired_bootstrap(first, second, n_bootstrap=1000, seed=3)
        self.assertEqual(result["n_groups"], 2)
        self.assertAlmostEqual(result["mean_difference"], 0.1)


if __name__ == "__main__":
    unittest.main()
