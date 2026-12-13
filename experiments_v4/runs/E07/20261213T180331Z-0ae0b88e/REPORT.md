# E07 Poisson regression complementarity

## Metrics

```
fold     model    rows  search_groups  evaluated_groups     ndcg
  T2       Y42  618995          18349              5958 0.301110
  T2     R_RAW  618995          18349              5958 0.297885
  T2 R_POISSON  618995          18349              5958 0.297572
  T2     B_RAW  618995          18349              5958 0.302702
  T2     B_MIX  618995          18349              5958 0.302678
  T2 B_POISSON  618995          18349              5958 0.302996
  T3       Y42  628634          18301              5938 0.290715
  T3     R_RAW  628634          18301              5938 0.288316
  T3 R_POISSON  628634          18301              5938 0.289263
  T3     B_RAW  628634          18301              5938 0.292522
  T3     B_MIX  628634          18301              5938 0.292393
  T3 B_POISSON  628634          18301              5938 0.292345
 T23       Y42 1247629          36650             11896 0.295921
 T23     R_RAW 1247629          36650             11896 0.293108
 T23 R_POISSON 1247629          36650             11896 0.293424
 T23     B_RAW 1247629          36650             11896 0.297621
 T23     B_MIX 1247629          36650             11896 0.297544
 T23 B_POISSON 1247629          36650             11896 0.297679
```

## Paired comparisons

```
fold            comparison  groups  baseline  challenger     delta  improved  degraded  unchanged  ci_lower  ci_upper
  T2     B_MIX minus B_RAW    5958  0.302702    0.302678 -0.000024       479       503       4976 -0.001190  0.001128
  T3     B_MIX minus B_RAW    5938  0.292522    0.292393 -0.000129       420       398       5120 -0.001168  0.000882
 T23     B_MIX minus B_RAW   11896  0.297621    0.297544 -0.000076       899       901      10096 -0.000858  0.000702
  T2 B_POISSON minus B_RAW    5958  0.302702    0.302996  0.000294       750       808       4400 -0.001356  0.001888
  T3 B_POISSON minus B_RAW    5938  0.292522    0.292345 -0.000177       704       681       4553 -0.001589  0.001249
 T23 B_POISSON minus B_RAW   11896  0.297621    0.297679  0.000059      1454      1489       8953 -0.001026  0.001132
  T2 R_POISSON minus R_RAW    5958  0.297885    0.297572 -0.000313      1422      1484       3052 -0.003663  0.003057
  T3 R_POISSON minus R_RAW    5938  0.288316    0.289263  0.000947      1407      1396       3135 -0.002051  0.003987
 T23 R_POISSON minus R_RAW   11896  0.293108    0.293424  0.000316      2829      2880       6187 -0.002021  0.002541
```

## Segments and zero counts (fold totals repeated)

```
fold            comparison           segment  searches     delta  recovered_zero  newly_zero  net_zero_reduction
  T2     B_MIX minus B_RAW      one_positive      3172  0.000613              33          27                   6
  T2     B_MIX minus B_RAW multiple_positive      2786 -0.000749              33          27                   6
  T2 B_POISSON minus B_RAW      one_positive      3172  0.000345              66          54                  12
  T2 B_POISSON minus B_RAW multiple_positive      2786  0.000236              66          54                  12
  T3     B_MIX minus B_RAW      one_positive      3199 -0.000066              26          23                   3
  T3     B_MIX minus B_RAW multiple_positive      2739 -0.000204              26          23                   3
  T3 B_POISSON minus B_RAW      one_positive      3199 -0.000414              48          48                   0
  T3 B_POISSON minus B_RAW multiple_positive      2739  0.000100              48          48                   0
 T23     B_MIX minus B_RAW      one_positive      6371  0.000273              59          50                   9
 T23     B_MIX minus B_RAW multiple_positive      5525 -0.000479              59          50                   9
 T23 B_POISSON minus B_RAW      one_positive      6371 -0.000036             114         102                  12
 T23 B_POISSON minus B_RAW multiple_positive      5525  0.000168             114         102                  12
```
