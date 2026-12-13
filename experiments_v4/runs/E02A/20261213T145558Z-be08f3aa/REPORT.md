# E02-A

Status: PASS

## Metrics

```json
{
  "Champion": {
    "rows": 618995,
    "search_groups": 18349,
    "evaluated_groups": 5958,
    "ndcg": 0.30110970565437917
  },
  "R_RAW": {
    "rows": 618995,
    "search_groups": 18349,
    "evaluated_groups": 5958,
    "ndcg": 0.29788491998417443
  },
  "R_NORM": {
    "rows": 618995,
    "search_groups": 18349,
    "evaluated_groups": 5958,
    "ndcg": 0.29946620095446147
  }
}
```

## Paired comparisons

```json
[
  {
    "comparison": "R_RAW minus Champion",
    "baseline_ndcg": 0.30110970565437917,
    "challenger_ndcg": 0.29788491998417443,
    "delta": -0.0032247856702046687,
    "ci_lower": -0.007532548404267277,
    "ci_upper": 0.0011820924651016096,
    "improved": 1691,
    "degraded": 1670,
    "unchanged": 2597
  },
  {
    "comparison": "R_NORM minus Champion",
    "baseline_ndcg": 0.30110970565437917,
    "challenger_ndcg": 0.29946620095446147,
    "delta": -0.0016435046999176035,
    "ci_lower": -0.005874623454020574,
    "ci_upper": 0.002641789725566368,
    "improved": 1638,
    "degraded": 1694,
    "unchanged": 2626
  },
  {
    "comparison": "R_NORM minus R_RAW",
    "baseline_ndcg": 0.29788491998417443,
    "challenger_ndcg": 0.29946620095446147,
    "delta": 0.0015812809702870653,
    "ci_lower": -0.0016756826324063564,
    "ci_upper": 0.004961195579244266,
    "improved": 1362,
    "degraded": 1440,
    "unchanged": 3156
  }
]
```

## Segments

```json
[
  {
    "segment": "SINGLE_POSITIVE",
    "evaluated_searches": 3172,
    "Champion_ndcg": 0.2735238295303915,
    "Champion_zero_rate": 0.49495586380832285,
    "R_RAW_ndcg": 0.26730241379266517,
    "R_RAW_zero_rate": 0.5081967213114754,
    "R_NORM_ndcg": 0.27036195704736277,
    "R_NORM_zero_rate": 0.5022068095838588,
    "R_NORM_minus_R_RAW": 0.0030595432546975943,
    "R_NORM_minus_Champion": -0.003161872483028738
  },
  {
    "segment": "MULTIPLE_POSITIVES",
    "evaluated_searches": 2786,
    "Champion_ndcg": 0.3325176019448633,
    "Champion_zero_rate": 0.19418521177315148,
    "R_RAW_ndcg": 0.3327046291153545,
    "R_RAW_zero_rate": 0.19597989949748743,
    "R_NORM_ndcg": 0.33260283472090707,
    "R_NORM_zero_rate": 0.19454414931801867,
    "R_NORM_minus_R_RAW": -0.00010179439444740757,
    "R_NORM_minus_Champion": 8.523277604377544e-05
  }
]
```

## Target statistics

```json
{
  "training_rows": 1346832,
  "training_searches": 39306,
  "all_zero_training_searches": 26307,
  "positive_training_searches": 12999,
  "positive_candidates": 26400,
  "raw_mean": 0.02057123679865046,
  "raw_std": 0.15184567759825712,
  "normalized_mean": 0.01146872814980672,
  "normalized_std": 0.0898371922792633,
  "normalized_positive_mean": 0.5850928057371396,
  "normalized_positive_quantiles": {
    "0": 0.10151889779182469,
    "0.25": 0.3391602052736161,
    "0.5": 0.46927872602275644,
    "0.75": 1.0,
    "0.9": 1.0,
    "0.95": 1.0,
    "0.99": 1.0,
    "1": 1.0
  },
  "training_idcg_summary": {
    "0": 0.0,
    "0.25": 0.0,
    "0.5": 0.0,
    "0.75": 1.0,
    "0.9": 1.6309297535714575,
    "0.95": 2.5616063116448506,
    "0.99": 3.9534645161064765,
    "1": 9.850382753865262
  }
}
```

## Model parameters

```json
{
  "catboost_version": "1.2.10",
  "requested": {
    "loss_function": "RMSE",
    "iterations": 900,
    "depth": 7,
    "learning_rate": 0.05,
    "l2_leaf_reg": 5.0,
    "random_seed": 42,
    "task_type": "CPU",
    "thread_count": 4,
    "allow_writing_files": false,
    "use_best_model": false,
    "verbose": false
  },
  "models": {
    "R_RAW": {
      "effective": {
        "nan_mode": "Min",
        "eval_metric": "RMSE",
        "iterations": 900,
        "sampling_frequency": "PerTree",
        "leaf_estimation_method": "Newton",
        "random_score_type": "NormalWithModelSizeDecrease",
        "grow_policy": "SymmetricTree",
        "penalties_coefficient": 1,
        "boosting_type": "Plain",
        "model_shrink_mode": "Constant",
        "feature_border_type": "GreedyLogSum",
        "bayesian_matrix_reg": 0.10000000149011612,
        "eval_fraction": 0,
        "force_unit_auto_pair_weights": false,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "rsm": 1,
        "boost_from_average": true,
        "model_size_reg": 0.5,
        "pool_metainfo_options": {
          "tags": {}
        },
        "subsample": 0.800000011920929,
        "use_best_model": false,
        "random_seed": 42,
        "depth": 7,
        "posterior_sampling": false,
        "border_count": 254,
        "classes_count": 0,
        "auto_class_weights": "None",
        "sparse_features_conflict_fraction": 0,
        "leaf_estimation_backtracking": "AnyImprovement",
        "best_model_min_trees": 1,
        "model_shrink_rate": 0,
        "min_data_in_leaf": 1,
        "loss_function": "RMSE",
        "learning_rate": 0.05000000074505806,
        "score_function": "Cosine",
        "task_type": "CPU",
        "leaf_estimation_iterations": 1,
        "bootstrap_type": "MVS",
        "max_leaves": 128
      },
      "training_seconds": 102.7891133919984,
      "tree_count": 900
    },
    "R_NORM": {
      "effective": {
        "nan_mode": "Min",
        "eval_metric": "RMSE",
        "iterations": 900,
        "sampling_frequency": "PerTree",
        "leaf_estimation_method": "Newton",
        "random_score_type": "NormalWithModelSizeDecrease",
        "grow_policy": "SymmetricTree",
        "penalties_coefficient": 1,
        "boosting_type": "Plain",
        "model_shrink_mode": "Constant",
        "feature_border_type": "GreedyLogSum",
        "bayesian_matrix_reg": 0.10000000149011612,
        "eval_fraction": 0,
        "force_unit_auto_pair_weights": false,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "rsm": 1,
        "boost_from_average": true,
        "model_size_reg": 0.5,
        "pool_metainfo_options": {
          "tags": {}
        },
        "subsample": 0.800000011920929,
        "use_best_model": false,
        "random_seed": 42,
        "depth": 7,
        "posterior_sampling": false,
        "border_count": 254,
        "classes_count": 0,
        "auto_class_weights": "None",
        "sparse_features_conflict_fraction": 0,
        "leaf_estimation_backtracking": "AnyImprovement",
        "best_model_min_trees": 1,
        "model_shrink_rate": 0,
        "min_data_in_leaf": 1,
        "loss_function": "RMSE",
        "learning_rate": 0.05000000074505806,
        "score_function": "Cosine",
        "task_type": "CPU",
        "leaf_estimation_iterations": 1,
        "bootstrap_type": "MVS",
        "max_leaves": 128
      },
      "training_seconds": 104.72971545699693,
      "tree_count": 900
    }
  }
}
```

## Validation and resources

```json
{
  "synthetic_[0, 0, 0]": true,
  "synthetic_[1, 0, 0]": true,
  "synthetic_[3, 0, 0]": true,
  "synthetic_[1, 1, 0]": true,
  "synthetic_[3, 1, 0]": true,
  "synthetic_[3, 3, 0]": true,
  "synthetic_[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]": true,
  "synthetic_[0, 3, 0, 1]": true,
  "champion_feature_schema": true,
  "memory": [
    {
      "phase": "feature construction",
      "available_gib": 8.10390853881836,
      "required_gib": 4.5
    },
    {
      "phase": "R_RAW fitting",
      "available_gib": 7.120540618896484,
      "required_gib": 4.0
    },
    {
      "phase": "R_NORM fitting",
      "available_gib": 6.924388885498047,
      "required_gib": 4.0
    }
  ],
  "split_days": true,
  "unique_candidate_keys": true,
  "disjoint_searches": true,
  "grouping_contiguous": true,
  "complete_searches": "All rows from selected days retained; search IDs checked disjoint across selected splits.",
  "validation_size": true,
  "champion_control": true,
  "target_domain": true,
  "normalized_finite_range": true,
  "positive_and_zero_alignment": true,
  "single_positive_normalized_one": true,
  "positive_normalized_ideal_one": true,
  "zero_searches_retained": true,
  "R_RAW_model_schema": true,
  "R_RAW_evaluated_searches": true,
  "R_NORM_model_schema": true,
  "R_NORM_evaluated_searches": true,
  "segment_partition": true,
  "status": "PASS",
  "runtime_seconds": 300.2124316349946,
  "peak_rss_mib": 1554.8046875
}
```
