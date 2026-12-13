# E04-B temporal seed verification

No new Champion or public leaderboard inference.

## Metrics

```
fold   model    rows  search_groups  evaluated_groups     ndcg
  T2     Y42  618995          18349              5958 0.301110
  T3     Y42  628634          18301              5938 0.290715
 T23     Y42 1247629          36650             11896 0.295921
  T2   Y2026  618995          18349              5958 0.298894
  T3   Y2026  628634          18301              5938 0.292625
 T23   Y2026 1247629          36650             11896 0.295765
  T2   R_RAW  618995          18349              5958 0.297885
  T3   R_RAW  628634          18301              5938 0.288316
 T23   R_RAW 1247629          36650             11896 0.293108
  T2  Y_AVG2  618995          18349              5958 0.302154
  T3  Y_AVG2  628634          18301              5938 0.292791
 T23  Y_AVG2 1247629          36650             11896 0.297480
  T2   B_RAW  618995          18349              5958 0.302702
  T3   B_RAW  628634          18301              5938 0.292522
 T23   B_RAW 1247629          36650             11896 0.297621
  T2 B_SEED2  618995          18349              5958 0.304532
  T3 B_SEED2  628634          18301              5938 0.292876
 T23 B_SEED2 1247629          36650             11896 0.298714
```

## Paired comparisons

```
fold          comparison  groups  baseline  challenger     delta  improved  degraded  unchanged  ci_lower  ci_upper
  T2 B_SEED2 minus B_RAW    5958  0.302702    0.304532  0.001830      1017       973       3968 -0.000108  0.003775
  T3 B_SEED2 minus B_RAW    5938  0.292522    0.292876  0.000354       976       947       4015 -0.001545  0.002275
 T23 B_SEED2 minus B_RAW   11896  0.297621    0.298714  0.001093      1993      1920       7983 -0.000239  0.002469
  T2    Y_AVG2 minus Y42    5958  0.301110    0.302154  0.001044      1167      1118       3673 -0.001312  0.003391
  T3    Y_AVG2 minus Y42    5938  0.290715    0.292791  0.002077      1149      1038       3751 -0.000058  0.004215
 T23    Y_AVG2 minus Y42   11896  0.295921    0.297480  0.001559      2316      2156       7424 -0.000015  0.003129
  T2     Y2026 minus Y42    5958  0.301110    0.298894 -0.002216      1484      1541       2933 -0.005725  0.001241
  T3     Y2026 minus Y42    5938  0.290715    0.292625  0.001911      1491      1395       3052 -0.001338  0.005140
 T23     Y2026 minus Y42   11896  0.295921    0.295765 -0.000156      2975      2936       5985 -0.002509  0.002186
```

## Segments

```
fold           segment  searches    B_RAW  B_SEED2    delta  weighted_contribution
  T2   SINGLE_POSITIVE      3172 0.274922 0.276731 0.001810               0.000963
  T2 MULTIPLE_POSITIVE      2786 0.334331 0.336184 0.001854               0.000867
  T3   SINGLE_POSITIVE      3199 0.265453 0.265975 0.000523               0.000282
  T3 MULTIPLE_POSITIVE      2739 0.324138 0.324294 0.000157               0.000072
 T23   SINGLE_POSITIVE      6371 0.270167 0.271331 0.001163               0.000623
 T23 MULTIPLE_POSITIVE      5525 0.329278 0.330290 0.001012               0.000470
```

## Complementarity

```
fold  mean_top10_set_overlap  changed_top1_percent  recovered_zero  newly_zero  net_zero_reduction
  T2                0.941390             12.437059             121          98                  23
  T3                0.943062             11.940047              89         105                 -16
 T23                0.942224             12.188971             210         203                   7
```
