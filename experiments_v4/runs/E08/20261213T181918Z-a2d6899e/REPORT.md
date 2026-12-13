# E08: fixed regression-weight challenger

Prediction only; no model fits. No automatic promotion.

Reconstruction max absolute errors: {'T2': 0.0, 'T3': 0.0}

## NDCG@10

```
fold model    rows  search_groups  evaluated_groups       ndcg
  T2   Y42  618995          18349              5958 0.30110971
  T2 R_RAW  618995          18349              5958 0.29788492
  T2 B_RAW  618995          18349              5958 0.30270174
  T2 B_R35  618995          18349              5958 0.30352426
  T3   Y42  628634          18301              5938 0.29071460
  T3 R_RAW  628634          18301              5938 0.28831565
  T3 B_RAW  628634          18301              5938 0.29252218
  T3 B_R35  628634          18301              5938 0.29213509
 T23   Y42 1247629          36650             11896 0.29592089
 T23 R_RAW 1247629          36650             11896 0.29310833
 T23 B_RAW 1247629          36650             11896 0.29762052
 T23 B_R35 1247629          36650             11896 0.29783925
```

## Paired bootstrap

```
fold        comparison  groups   baseline  challenger       delta  improved  degraded  unchanged    ci_lower   ci_upper
  T2 B_R35 minus B_RAW    5958 0.30270174  0.30352426  0.00082252       809       766       4383 -0.00069253 0.00235591
  T3 B_R35 minus B_RAW    5938 0.29252218  0.29213509 -0.00038709       736       771       4431 -0.00195443 0.00119159
 T23 B_R35 minus B_RAW   11896 0.29762052  0.29783925  0.00021873      1545      1537       8814 -0.00083800 0.00131681
```

## Segments and zero transitions (fold totals repeated)

```
fold           segment  searches  mean_delta  recovered_zero  newly_zero  net_zero_reduction
  T2   single_positive      3172 -0.00021141              59          58                   1
  T2 multiple_positive      2786  0.00199970              59          58                   1
  T2           contact       284 -0.00066912              59          58                   1
  T3   single_positive      3199  0.00054483              67          81                 -14
  T3 multiple_positive      2739 -0.00147552              67          81                 -14
  T3           contact       241  0.00815491              67          81                 -14
 T23   single_positive      6371  0.00016831             126         139                 -13
 T23 multiple_positive      5525  0.00027687             126         139                 -13
 T23           contact       525  0.00338153             126         139                 -13
```

## Ranking changes

```
fold  evaluated_searches  changed_top1  fraction_top1  changed_top10_membership  fraction_top10_membership
  T2                5958           533     0.08945955                      1926                 0.32326284
  T3                5938           471     0.07931964                      2020                 0.34018188
 T23               11896          1004     0.08439812                      3946                 0.33170814
```
