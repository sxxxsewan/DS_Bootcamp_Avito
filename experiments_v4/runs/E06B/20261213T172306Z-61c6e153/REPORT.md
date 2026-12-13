# E06-B controlled structured matching regression

## Metrics

```
fold    model    rows  search_groups  evaluated_groups     ndcg
  T2      Y42  618995          18349              5958 0.301110
  T2    R_RAW  618995          18349              5958 0.297885
  T2 R_MATCH3  618995          18349              5958 0.296416
  T2    B_RAW  618995          18349              5958 0.302702
  T2 B_MATCH3  618995          18349              5958 0.302827
  T3      Y42  628634          18301              5938 0.290715
  T3    R_RAW  628634          18301              5938 0.288316
  T3 R_MATCH3  628634          18301              5938 0.289546
  T3    B_RAW  628634          18301              5938 0.292522
  T3 B_MATCH3  628634          18301              5938 0.293315
 T23      Y42 1247629          36650             11896 0.295921
 T23    R_RAW 1247629          36650             11896 0.293108
 T23 R_MATCH3 1247629          36650             11896 0.292987
 T23    B_RAW 1247629          36650             11896 0.297621
 T23 B_MATCH3 1247629          36650             11896 0.298079
```

## Paired comparisons

```
fold           comparison  groups  baseline  challenger     delta  improved  degraded  unchanged  ci_lower  ci_upper
  T2 B_MATCH3 minus B_RAW    5958  0.302702    0.302827  0.000126       636       637       4685 -0.001315  0.001583
  T3 B_MATCH3 minus B_RAW    5938  0.292522    0.293315  0.000793       592       575       4771 -0.000543  0.002126
 T23 B_MATCH3 minus B_RAW   11896  0.297621    0.298079  0.000459      1228      1212       9456 -0.000515  0.001441
  T2 R_MATCH3 minus R_RAW    5958  0.297885    0.296416 -0.001469      1232      1320       3406 -0.004309  0.001372
  T3 R_MATCH3 minus R_RAW    5938  0.288316    0.289546  0.001231      1266      1206       3466 -0.001432  0.003868
 T23 R_MATCH3 minus R_RAW   11896  0.293108    0.292987 -0.000121      2498      2526       6872 -0.002078  0.001815
```

## Segments and zero counts (fold totals repeated)

```
fold           segment  searches    B_RAW  B_MATCH3     delta  recovered_zero  newly_zero  net_zero_reduction
  T2      one_positive      3172 0.274922  0.275351  0.000429              50          39                  11
  T2 multiple_positive      2786 0.334331  0.334110 -0.000220              50          39                  11
  T3      one_positive      3199 0.265453  0.266996  0.001544              48          43                   5
  T3 multiple_positive      2739 0.324138  0.324053 -0.000084              48          43                   5
 T23      one_positive      6371 0.270167  0.271156  0.000989              98          82                  16
 T23 multiple_positive      5525 0.329278  0.329125 -0.000153              98          82                  16
```

## Feature importance

```
fold                   feature  importance
  T2 compact_query_containment    0.106466
  T2   ordered_bigram_coverage    0.618753
  T2 ordered_subsequence_match    0.075132
  T3 compact_query_containment    0.110526
  T3   ordered_bigram_coverage    0.726059
  T3 ordered_subsequence_match    0.047912
```
