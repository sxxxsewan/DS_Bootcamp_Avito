# E06-C controlled structured matching YetiRank

## Metrics

```
fold     model    rows  search_groups  evaluated_groups     ndcg
  T2       Y42  618995          18349              5958 0.301110
  T2     R_RAW  618995          18349              5958 0.297885
  T2  Y_MATCH3  618995          18349              5958 0.298852
  T2     B_RAW  618995          18349              5958 0.302702
  T2 B_YMATCH3  618995          18349              5958 0.301247
  T3       Y42  628634          18301              5938 0.290715
  T3     R_RAW  628634          18301              5938 0.288316
  T3  Y_MATCH3  628634          18301              5938 0.292715
  T3     B_RAW  628634          18301              5938 0.292522
  T3 B_YMATCH3  628634          18301              5938 0.293290
 T23       Y42 1247629          36650             11896 0.295921
 T23     R_RAW 1247629          36650             11896 0.293108
 T23  Y_MATCH3 1247629          36650             11896 0.295789
 T23     B_RAW 1247629          36650             11896 0.297621
 T23 B_YMATCH3 1247629          36650             11896 0.297275
```

## Paired comparisons

```
fold            comparison  groups  baseline  challenger     delta  improved  degraded  unchanged  ci_lower  ci_upper
  T2 B_YMATCH3 minus B_RAW    5958  0.302702    0.301247 -0.001455      1362      1410       3186 -0.004463  0.001438
  T3 B_YMATCH3 minus B_RAW    5938  0.292522    0.293290  0.000767      1308      1293       3337 -0.001988  0.003533
 T23 B_YMATCH3 minus B_RAW   11896  0.297621    0.297275 -0.000346      2670      2703       6523 -0.002413  0.001601
  T2    Y_MATCH3 minus Y42    5958  0.301110    0.298852 -0.002257      1504      1578       2876 -0.005784  0.001235
  T3    Y_MATCH3 minus Y42    5938  0.290715    0.292715  0.002001      1443      1443       3052 -0.001232  0.005174
 T23    Y_MATCH3 minus Y42   11896  0.295921    0.295789 -0.000132      2947      3021       5928 -0.002471  0.002224
```

## Segments and zero counts (fold totals repeated)

```
fold           segment  searches    B_RAW  B_YMATCH3     delta  recovered_zero  newly_zero  net_zero_reduction
  T2      one_positive      3172 0.274922   0.273250 -0.001672             196         221                 -25
  T2 multiple_positive      2786 0.334331   0.333122 -0.001208             196         221                 -25
  T3      one_positive      3199 0.265453   0.267127  0.001674             182         200                 -18
  T3 multiple_positive      2739 0.324138   0.323846 -0.000292             182         200                 -18
 T23      one_positive      6371 0.270167   0.270175  0.000008             378         421                 -43
 T23 multiple_positive      5525 0.329278   0.328524 -0.000754             378         421                 -43
```

## Feature importance

```
fold                   feature  importance
  T2 compact_query_containment    0.294052
  T2   ordered_bigram_coverage    1.032829
  T2 ordered_subsequence_match    0.336369
  T3 compact_query_containment    0.396427
  T3   ordered_bigram_coverage    0.790607
  T3 ordered_subsequence_match    0.425817
```
