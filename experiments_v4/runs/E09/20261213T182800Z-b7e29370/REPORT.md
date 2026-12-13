# E09 final temporal validation

T4 is a historical temporal holdout, not perfectly independent unseen data. No automatic promotion.

T3 reconstruction errors: {'B_RAW': 0.0, 'B_MATCH3': 0.0, 'B_R35': 0.0}

## NDCG@10

```
fold    model    rows  search_groups  evaluated_groups       ndcg
  T3      Y42  628634          18301              5938 0.29071460
  T3    R_RAW  628634          18301              5938 0.28831565
  T3 R_MATCH3  628634          18301              5938 0.28954617
  T3    B_RAW  628634          18301              5938 0.29252218
  T3 B_MATCH3  628634          18301              5938 0.29331493
  T3    B_R35  628634          18301              5938 0.29213509
  T4      Y42  646811          19084              6397 0.29993661
  T4    R_RAW  646811          19084              6397 0.29296699
  T4 R_MATCH3  646811          19084              6397 0.29419984
  T4    B_RAW  646811          19084              6397 0.30053844
  T4 B_MATCH3  646811          19084              6397 0.29977834
  T4    B_R35  646811          19084              6397 0.29876459
 T34      Y42 1275445          37385             12335 0.29549719
 T34    R_RAW 1275445          37385             12335 0.29072786
 T34 R_MATCH3 1275445          37385             12335 0.29195959
 T34    B_RAW 1275445          37385             12335 0.29667945
 T34 B_MATCH3 1275445          37385             12335 0.29666689
 T34    B_R35 1275445          37385             12335 0.29557319
```

## Paired bootstrap

```
fold           comparison  groups   baseline  challenger       delta  improved  degraded  unchanged    ci_lower    ci_upper
  T3 B_MATCH3 minus B_RAW    5938 0.29252218  0.29331493  0.00079275       592       575       4771 -0.00054780  0.00213249
  T4 B_MATCH3 minus B_RAW    6397 0.30053844  0.29977834 -0.00076010       561       571       5265 -0.00187831  0.00036607
 T34 B_MATCH3 minus B_RAW   12335 0.29667945  0.29666689 -0.00001256      1153      1146      10036 -0.00086919  0.00085478
  T3    B_R35 minus B_RAW    5938 0.29252218  0.29213509 -0.00038709       736       771       4431 -0.00197240  0.00120858
  T4    B_R35 minus B_RAW    6397 0.30053844  0.29876459 -0.00177384       702       747       4948 -0.00311888 -0.00041959
 T34    B_R35 minus B_RAW   12335 0.29667945  0.29557319 -0.00110627      1438      1518       9379 -0.00214419 -0.00005886
```

## Segments and zero transitions

```
fold           comparison           segment  searches  mean_delta  recovered_zero  newly_zero  net_zero_reduction
  T3 B_MATCH3 minus B_RAW      one_positive      3199  0.00154377              48          43                   5
  T3 B_MATCH3 minus B_RAW multiple_positive      2739 -0.00008440              48          43                   5
  T3 B_MATCH3 minus B_RAW          target_3       241 -0.00001887              48          43                   5
  T4 B_MATCH3 minus B_RAW      one_positive      3415 -0.00048749              38          54                 -16
  T4 B_MATCH3 minus B_RAW multiple_positive      2982 -0.00107229              38          54                 -16
  T4 B_MATCH3 minus B_RAW          target_3       281 -0.00240191              38          54                 -16
 T34 B_MATCH3 minus B_RAW      one_positive      6614  0.00049497              86          97                 -11
 T34 B_MATCH3 minus B_RAW multiple_positive      5721 -0.00059932              86          97                 -11
 T34 B_MATCH3 minus B_RAW          target_3       522 -0.00130169              86          97                 -11
  T3    B_R35 minus B_RAW      one_positive      3199  0.00054483              67          81                 -14
  T3    B_R35 minus B_RAW multiple_positive      2739 -0.00147552              67          81                 -14
  T3    B_R35 minus B_RAW          target_3       241  0.00815491              67          81                 -14
  T4    B_R35 minus B_RAW      one_positive      3415 -0.00153454              50          62                 -12
  T4    B_R35 minus B_RAW multiple_positive      2982 -0.00204790              50          62                 -12
  T4    B_R35 minus B_RAW          target_3       281 -0.00054085              50          62                 -12
 T34    B_R35 minus B_RAW      one_positive      6614 -0.00052881             117         143                 -26
 T34    B_R35 minus B_RAW multiple_positive      5721 -0.00177386             117         143                 -26
 T34    B_R35 minus B_RAW          target_3       522  0.00347386             117         143                 -26
```
