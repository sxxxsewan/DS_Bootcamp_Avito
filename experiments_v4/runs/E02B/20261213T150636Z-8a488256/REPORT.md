# E02-B

Status: PASS

## Metrics

```json
[
  {
    "fold": "T2",
    "model": "Champion",
    "ndcg": 0.30110970565437917,
    "evaluated_searches": 5958
  },
  {
    "fold": "T3",
    "model": "Champion",
    "ndcg": 0.2907146046863154,
    "evaluated_searches": 5938
  },
  {
    "fold": "T23",
    "model": "Champion",
    "ndcg": 0.29592089348656114,
    "evaluated_searches": 11896
  },
  {
    "fold": "T2",
    "model": "R_RAW",
    "ndcg": 0.29788491998417443,
    "evaluated_searches": 5958
  },
  {
    "fold": "T3",
    "model": "R_RAW",
    "ndcg": 0.28831564936198406,
    "evaluated_searches": 5938
  },
  {
    "fold": "T23",
    "model": "R_RAW",
    "ndcg": 0.29310832878086523,
    "evaluated_searches": 11896
  },
  {
    "fold": "T2",
    "model": "R_NORM",
    "ndcg": 0.29946620095446147,
    "evaluated_searches": 5958
  },
  {
    "fold": "T3",
    "model": "R_NORM",
    "ndcg": 0.2876413466970562,
    "evaluated_searches": 5938
  },
  {
    "fold": "T23",
    "model": "R_NORM",
    "ndcg": 0.2935637140193175,
    "evaluated_searches": 11896
  }
]
```

## Paired comparisons

```json
[
  {
    "fold": "T2",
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
    "fold": "T3",
    "comparison": "R_RAW minus Champion",
    "baseline_ndcg": 0.2907146046863154,
    "challenger_ndcg": 0.28831564936198406,
    "delta": -0.002398955324331293,
    "ci_lower": -0.006388121876294656,
    "ci_upper": 0.001775624137462899,
    "improved": 1596,
    "degraded": 1690,
    "unchanged": 2652
  },
  {
    "fold": "T23",
    "comparison": "R_RAW minus Champion",
    "baseline_ndcg": 0.29592089348656114,
    "challenger_ndcg": 0.29310832878086523,
    "delta": -0.0028125647056959175,
    "ci_lower": -0.005823735733564724,
    "ci_upper": 0.00023693988946444597,
    "improved": 3287,
    "degraded": 3360,
    "unchanged": 5249
  },
  {
    "fold": "T2",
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
    "fold": "T3",
    "comparison": "R_NORM minus Champion",
    "baseline_ndcg": 0.2907146046863154,
    "challenger_ndcg": 0.2876413466970562,
    "delta": -0.003073257989259134,
    "ci_lower": -0.007051185170434549,
    "ci_upper": 0.0009392642752944813,
    "improved": 1545,
    "degraded": 1708,
    "unchanged": 2685
  },
  {
    "fold": "T23",
    "comparison": "R_NORM minus Champion",
    "baseline_ndcg": 0.29592089348656114,
    "challenger_ndcg": 0.2935637140193176,
    "delta": -0.0023571794672435963,
    "ci_lower": -0.00531986887251737,
    "ci_upper": 0.0005524542421793015,
    "improved": 3183,
    "degraded": 3402,
    "unchanged": 5311
  },
  {
    "fold": "T2",
    "comparison": "R_NORM minus R_RAW",
    "baseline_ndcg": 0.29788491998417443,
    "challenger_ndcg": 0.29946620095446147,
    "delta": 0.0015812809702870653,
    "ci_lower": -0.0016756826324063564,
    "ci_upper": 0.004961195579244266,
    "improved": 1362,
    "degraded": 1440,
    "unchanged": 3156
  },
  {
    "fold": "T3",
    "comparison": "R_NORM minus R_RAW",
    "baseline_ndcg": 0.28831564936198406,
    "challenger_ndcg": 0.2876413466970562,
    "delta": -0.0006743026649278415,
    "ci_lower": -0.003834497357182376,
    "ci_upper": 0.0023893300299127253,
    "improved": 1362,
    "degraded": 1414,
    "unchanged": 3162
  },
  {
    "fold": "T23",
    "comparison": "R_NORM minus R_RAW",
    "baseline_ndcg": 0.29310832878086523,
    "challenger_ndcg": 0.2935637140193176,
    "delta": 0.000455385238452321,
    "ci_lower": -0.0018620826723345374,
    "ci_upper": 0.0027387251990121345,
    "improved": 2724,
    "degraded": 2854,
    "unchanged": 6318
  }
]
```

## Segments

```json
[
  {
    "fold": "T2",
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
    "fold": "T2",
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
  },
  {
    "fold": "T3",
    "segment": "SINGLE_POSITIVE",
    "evaluated_searches": 3199,
    "Champion_ndcg": 0.2615374899850566,
    "Champion_zero_rate": 0.5007814942169428,
    "R_RAW_ndcg": 0.2640649556810165,
    "R_RAW_zero_rate": 0.5023444826508284,
    "R_NORM_ndcg": 0.26340255704983545,
    "R_NORM_zero_rate": 0.503907471084714,
    "R_NORM_minus_R_RAW": -0.0006623986311810603,
    "R_NORM_minus_Champion": 0.001865067064778847
  },
  {
    "fold": "T3",
    "segment": "MULTIPLE_POSITIVES",
    "evaluated_searches": 2739,
    "Champion_ndcg": 0.3247918554819805,
    "Champion_zero_rate": 0.20299379335523915,
    "R_RAW_ndcg": 0.31663911379623566,
    "R_RAW_zero_rate": 0.21978824388462942,
    "R_NORM_ndcg": 0.31595090788050245,
    "R_NORM_zero_rate": 0.2139466958744067,
    "R_NORM_minus_R_RAW": -0.0006882059157332088,
    "R_NORM_minus_Champion": -0.008840947601478022
  },
  {
    "fold": "T23",
    "segment": "SINGLE_POSITIVE",
    "evaluated_searches": 6371,
    "Champion_ndcg": 0.2675052609845546,
    "Champion_zero_rate": 0.49788102338722334,
    "R_RAW_ndcg": 0.2656768246388174,
    "R_RAW_zero_rate": 0.5052582012242977,
    "R_NORM_ndcg": 0.26686751024276545,
    "R_NORM_zero_rate": 0.5030607439962329,
    "R_NORM_minus_R_RAW": 0.0011906856039480274,
    "R_NORM_minus_Champion": -0.0006377507417891781
  },
  {
    "fold": "T23",
    "segment": "MULTIPLE_POSITIVES",
    "evaluated_searches": 5525,
    "Champion_ndcg": 0.3286875893544857,
    "Champion_zero_rate": 0.19855203619909503,
    "R_RAW_ndcg": 0.3247402044168809,
    "R_RAW_zero_rate": 0.20778280542986424,
    "R_NORM_ndcg": 0.3243476985008404,
    "R_NORM_zero_rate": 0.2041628959276018,
    "R_NORM_minus_R_RAW": -0.00039250591604050866,
    "R_NORM_minus_Champion": -0.004339890853645334
  }
]
```

## Target statistics

```json
{
  "training_rows": 1965827,
  "training_searches": 57655,
  "all_zero_training_searches": 38698,
  "positive_training_searches": 18957,
  "positive_candidates": 38293,
  "raw_mean": 0.020473317336673066,
  "raw_std": 0.15177651900575717,
  "normalized_mean": 0.011441660628894311,
  "normalized_std": 0.0898277237103137,
  "normalized_positive_mean": 0.5873743344506155,
  "normalized_positive_quantiles": {
    "0": 0.10151889779182469,
    "0.25": 0.3903800499921017,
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
      "training_seconds": 158.71162674899824,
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
      "training_seconds": 157.81923975399695,
      "tree_count": 900
    }
  },
  "note": "Automatically derived target-dependent parameters may differ between folds."
}
```

## Validation and resources

```json
{
  "frozen_requested_parameters": true,
  "synthetic_[0, 0, 0]": true,
  "synthetic_[1, 0, 0]": true,
  "synthetic_[3, 0, 0]": true,
  "synthetic_[1, 1, 0]": true,
  "synthetic_[3, 1, 0]": true,
  "synthetic_[3, 3, 0]": true,
  "synthetic_[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]": true,
  "synthetic_[0, 3, 0, 1]": true,
  "T2_Champion_control": true,
  "T2_R_RAW_control": true,
  "T2_R_NORM_control": true,
  "champion_feature_schema": true,
  "memory": [
    {
      "phase": "feature construction",
      "available_gib": 7.92669677734375,
      "required_gib": 5.5
    },
    {
      "phase": "R_RAW fitting",
      "available_gib": 8.213947296142578,
      "required_gib": 4.5
    },
    {
      "phase": "R_NORM fitting",
      "available_gib": 7.976711273193359,
      "required_gib": 4.5
    }
  ],
  "split_days": true,
  "unique_candidate_keys": true,
  "disjoint_searches": true,
  "grouping_contiguous": true,
  "complete_searches_structural": "All selected-day rows retained, with search IDs disjoint across splits.",
  "train_size": true,
  "validation_size": true,
  "T3_champion_control": true,
  "target_domain": true,
  "normalized_finite_range": true,
  "positive_and_zero_alignment": true,
  "single_positive_normalized_one": true,
  "positive_normalized_ideal_one": true,
  "zero_searches_retained": true,
  "idf_training_only_structural": "fit_idf called only with training days 0, 1, 2.",
  "R_RAW_model_schema": true,
  "R_RAW_evaluated_searches": true,
  "R_NORM_model_schema": true,
  "R_NORM_evaluated_searches": true,
  "T23_disjoint_searches": true,
  "Champion_T23_counts": true,
  "T23_champion_control": true,
  "R_RAW_T23_counts": true,
  "R_NORM_T23_counts": true,
  "T2_R_RAW_minus_Champion_counts": true,
  "T3_R_RAW_minus_Champion_counts": true,
  "T23_R_RAW_minus_Champion_counts": true,
  "T2_R_NORM_minus_Champion_counts": true,
  "T3_R_NORM_minus_Champion_counts": true,
  "T23_R_NORM_minus_Champion_counts": true,
  "T2_R_NORM_minus_R_RAW_counts": true,
  "T3_R_NORM_minus_R_RAW_counts": true,
  "T23_R_NORM_minus_R_RAW_counts": true,
  "T2_SINGLE_POSITIVE_count": true,
  "T2_MULTIPLE_POSITIVES_count": true,
  "T3_SINGLE_POSITIVE_count": true,
  "T3_MULTIPLE_POSITIVES_count": true,
  "T23_SINGLE_POSITIVE_count": true,
  "T23_MULTIPLE_POSITIVES_count": true,
  "status": "PASS",
  "runtime_seconds": 481.46914309999556,
  "peak_rss_mib": 2113.640625
}
```
