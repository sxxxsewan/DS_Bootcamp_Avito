# E02-C controlled regression ensemble evaluation

Status: PASS. Fixed independent within-search z-score blends; no model training or weight optimization.

## Main metrics

fold    model  evaluated_searches     ndcg  delta_vs_champion  zero_ndcg_searches  zero_ndcg_rate
  T2 Champion                5958 0.301110           0.000000                2111        0.354314
  T2    R_RAW                5958 0.297885          -0.003225                2158        0.362202
  T2   R_NORM                5958 0.299466          -0.001644                2135        0.358342
  T2    B_RAW                5958 0.302702           0.001592                2094        0.351460
  T2   B_NORM                5958 0.303519           0.002409                2088        0.350453
  T3 Champion                5938 0.290715           0.000000                2158        0.363422
  T3    R_RAW                5938 0.288316          -0.002399                2209        0.372011
  T3   R_NORM                5938 0.287641          -0.003073                2198        0.370158
  T3    B_RAW                5938 0.292522           0.001808                2158        0.363422
  T3   B_NORM                5938 0.291514           0.000800                2161        0.363927
 T23 Champion               11896 0.295921           0.000000                4269        0.358860
 T23    R_RAW               11896 0.293108          -0.002813                4367        0.367098
 T23   R_NORM               11896 0.293564          -0.002357                4333        0.364240
 T23    B_RAW               11896 0.297621           0.001700                4252        0.357431
 T23   B_NORM               11896 0.297527           0.001606                4249        0.357179

## Paired bootstrap

fold baseline challenger  baseline_ndcg  challenger_ndcg  signed_delta  ci_lower  ci_upper  improved_searches  degraded_searches  unchanged_searches
  T2 Champion     B_NORM       0.301110         0.303519      0.002409  0.000351  0.004475               1034                967                3957
  T3 Champion     B_NORM       0.290715         0.291514      0.000800 -0.000942  0.002568                897                950                4091
 T23 Champion     B_NORM       0.295921         0.297527      0.001606  0.000277  0.002958               1931               1917                8048
  T2 Champion      B_RAW       0.301110         0.302702      0.001592 -0.000438  0.003694               1058                925                3975
  T3 Champion      B_RAW       0.290715         0.292522      0.001808  0.000025  0.003611                934                926                4078
 T23 Champion      B_RAW       0.295921         0.297621      0.001700  0.000336  0.003064               1992               1851                8053
  T2    B_RAW     B_NORM       0.302702         0.303519      0.000817 -0.000789  0.002391                769                785                4404
  T3    B_RAW     B_NORM       0.292522         0.291514     -0.001008 -0.002427  0.000423                679                733                4526
 T23    B_RAW     B_NORM       0.297621         0.297527     -0.000094 -0.001194  0.000983               1448               1518                8930

## Complementarity

fold alternative_model  mean_top10_overlap  champion_zero_searches  recovered_zero_searches  recovered_share_of_champion_zeros  new_zero_searches  new_zero_share_of_champion_positive_searches  net_zero_reduction  both_zero_searches  both_positive_searches
  T2             R_RAW            0.805404                    2111                      333                           0.157745                380                                      0.098778                 -47                1778                    3467
  T2            R_NORM            0.806244                    2111                      333                           0.157745                357                                      0.092800                 -24                1778                    3490
  T2             B_RAW            0.951645                    2111                      102                           0.048318                 85                                      0.022095                  17                2009                    3762
  T2            B_NORM            0.951712                    2111                      105                           0.049739                 82                                      0.021315                  23                2006                    3765
  T3             R_RAW            0.800842                    2158                      335                           0.155236                386                                      0.102116                 -51                1823                    3394
  T3            R_NORM            0.807797                    2158                      321                           0.148749                361                                      0.095503                 -40                1837                    3419
  T3             B_RAW            0.952358                    2158                       80                           0.037071                 80                                      0.021164                   0                2078                    3700
  T3            B_NORM            0.953789                    2158                       78                           0.036145                 81                                      0.021429                  -3                2080                    3699
 T23             R_RAW            0.803127                    4269                      668                           0.156477                766                                      0.100433                 -98                3601                    6861
 T23            R_NORM            0.807019                    4269                      654                           0.153197                718                                      0.094139                 -64                3615                    6909
 T23             B_RAW            0.952001                    4269                      182                           0.042633                165                                      0.021634                  17                4087                    7462
 T23            B_NORM            0.952749                    4269                      183                           0.042867                163                                      0.021371                  20                4086                    7464

## Segments

fold            segment  evaluated_searches  Champion_ndcg  Champion_zero_ndcg_rate  B_RAW_ndcg  B_RAW_zero_ndcg_rate  B_NORM_ndcg  B_NORM_zero_ndcg_rate  B_RAW_minus_Champion  B_NORM_minus_Champion
  T2    SINGLE_POSITIVE                3172       0.273524                 0.494956    0.274922              0.491173     0.276910               0.487705              0.001398               0.003386
  T2 MULTIPLE_POSITIVES                2786       0.332518                 0.194185    0.334331              0.192391     0.333814               0.194185              0.001813               0.001297
  T3    SINGLE_POSITIVE                3199       0.261537                 0.500781    0.265453              0.494217     0.264439               0.495155              0.003915               0.002902
  T3 MULTIPLE_POSITIVES                2739       0.324792                 0.202994    0.324138              0.210661     0.323136               0.210661             -0.000654              -0.001656
 T23    SINGLE_POSITIVE                6371       0.267505                 0.497881    0.270167              0.492701     0.270648               0.491446              0.002662               0.003143
 T23 MULTIPLE_POSITIVES                5525       0.328688                 0.198552    0.329278              0.201448     0.328521               0.202353              0.000590              -0.000167

Runtime: 158.16 seconds; peak RSS: 626624 KiB. See validation_checks.json for checks.
