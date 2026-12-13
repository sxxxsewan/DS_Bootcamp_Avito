# E04-A — controlled YetiRank seed averaging

Objective: evaluate one independently seeded YetiRank component on T2. B_RAW = 0.80 Z(Y42) + 0.20 Z(R_RAW).

## Frozen metric controls

{'Y42': {'rows': 618995, 'search_groups': 18349, 'evaluated_groups': 5958, 'ndcg': 0.30110970565437917}, 'R_RAW': {'rows': 618995, 'search_groups': 18349, 'evaluated_groups': 5958, 'ndcg': 0.29788491998417443}, 'B_RAW': {'rows': 618995, 'search_groups': 18349, 'evaluated_groups': 5958, 'ndcg': 0.30270174334500605}}

## Full frozen prediction parity

{'rows': 618995, 'exact_equal': 618995, 'max_abs_difference': 0.0, 'mean_abs_difference': 0.0, 'above_1e-10': 0}

## Constructor and effective parameter comparison

{'random_seed': [42, 2026]}

{'random_seed': {'Y42': 42, 'Y2026': 2026}}

Complete dictionaries: effective_parameters.json.

## Main metrics

  model     ndcg  delta_vs_Y42  delta_vs_B_RAW  evaluated_searches  zero_count  zero_rate
    Y42 0.301110      0.000000       -0.001592                5958        2111   0.354314
  Y2026 0.298894     -0.002216       -0.003808                5958        2132   0.357838
 Y_AVG2 0.302154      0.001044       -0.000548                5958        2096   0.351796
  R_RAW 0.297885     -0.003225       -0.004817                5958        2158   0.362202
  B_RAW 0.302702      0.001592        0.000000                5958        2094   0.351460
B_SEED2 0.304532      0.003422        0.001830                5958        2071   0.347600

## Primary and secondary paired bootstrap

         comparison  baseline  challenger  signed_delta     lower    upper  improved  degraded  unchanged
B_SEED2 minus B_RAW  0.302702    0.304532      0.001830 -0.000108 0.003775      1017       973       3968
   Y_AVG2 minus Y42  0.301110    0.302154      0.001044 -0.001312 0.003391      1167      1118       3673
    Y2026 minus Y42  0.301110    0.298894     -0.002216 -0.005725 0.001241      1484      1541       2933

## Seed diversity

          comparison  mean_top10_overlap  identical_ordered_top10_fraction  changed_membership_fraction  changed_top1_fraction  mean_within_search_correlation  valid_correlation_searches  baseline_zero  challenger_zero  recovered_zero  newly_zero  both_zero  net_zero_reduction
    Y2026 versus Y42            0.862773                          0.011413                     0.809500               0.332494                        0.945843                        5934           2111             2132             241         262       1870                 -21
B_SEED2 versus B_RAW            0.941390                          0.049849                     0.502014               0.124371                        0.989692                        5934           2094             2071             121          98       1973                  23

## Positive-count segments

          segment  searches    share      Y42    Y2026   Y_AVG2    B_RAW  B_SEED2  delta_seed  delta_ranker_average  delta_primary  weighted_primary
  SINGLE_POSITIVE      3172 0.532393 0.273524 0.271358 0.274922 0.274922 0.276731   -0.002166              0.001398       0.001810          0.000963
MULTIPLE_POSITIVE      2786 0.467607 0.332518 0.330245 0.333158 0.334331 0.336184   -0.002273              0.000641       0.001854          0.000867

## Validation checks

All checks passed; see validation_checks.json.

## Runtime and memory

Training: 371.03 seconds. See runtime.json for total time and peak RSS.

## Limitations

Single T2 fold and one additional seed do not establish seed stability or leaderboard improvement. No seed selection or new Champion is declared.

