# E06-A structured matching diagnostics

Frozen controls: {"T2": {"rows": 618995, "search_groups": 18349, "evaluated_groups": 5958, "ndcg": 0.30270174334500605}, "T3": {"rows": 628634, "search_groups": 18301, "evaluated_groups": 5938, "ndcg": 0.292522177779355}, "T23": {"rows": 1247629, "search_groups": 36650, "evaluated_groups": 11896, "ndcg": 0.2976205176953057}}

## T23 coverage and error-pair comparison

```
                  feature  applicable_search_pct  evaluated_variation_pct  search_macro_favorable_error  search_macro_favorable_controlled  non_tied_searches
   numeric_query_coverage              27.263302                27.084734                      0.457922                           0.443262                 47
         numeric_conflict              27.263302                24.571284                      0.604569                           0.513098                532
structured_token_coverage              99.997271                95.603564                      0.392347                           0.444950                391
compact_query_containment              98.447476                54.270343                      0.322515                           0.533173               1523
  ordered_bigram_coverage              86.163711                74.184600                      0.343519                           0.523413               2671
ordered_subsequence_match              86.163711                51.790518                      0.315039                           0.557482                739
mixed_identifier_coverage               9.787176                 8.532280                      0.434678                           0.500366                 91
 structured_coverage_gain              99.997271                22.595831                      0.447888                           0.447022                302
```

## T23 zero-NDCG oracle opportunities

```
period                   feature  zero_ndcg_searches  applicable_zero_ndcg_searches  strictly_favorable_searches  favorable_pct
   T23    numeric_query_coverage                4252                           1103                          176      15.956482
   T23          numeric_conflict                4252                           1103                          112      10.154125
   T23 structured_token_coverage                4252                           4252                          790      18.579492
   T23 compact_query_containment                4252                           4197                          275       6.552299
   T23   ordered_bigram_coverage                4252                           3701                          534      14.428533
   T23 ordered_subsequence_match                4252                           3701                          265       7.160227
   T23 mixed_identifier_coverage                4252                            373                           46      12.332440
   T23  structured_coverage_gain                4252                           4252                          205       4.821261
```

Highest observed controlled error-pair macro preference: ordered_subsequence_match (descriptive, coverage varies).

Error-only comparisons are conditional on misranking, not unconditional predictive ability. Controlled comparisons are descriptive, not independent or causal incremental value. Zero-NDCG opportunities are oracle comparisons, not achievable recovery rates. Pair counts are not independent significance samples.
