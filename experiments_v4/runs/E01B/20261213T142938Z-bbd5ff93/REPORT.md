# E01-B Champion oracle diagnostic

Oracle results are theoretical upper bounds, not achievable-performance predictions.
NDCG and positive coverage use evaluated searches; scoring fractions use all searches.

## Oracle metrics

fold   K  oracle_ndcg    delta  recovered_headroom_pct  positive_recall_pct  normalized_mass_coverage_pct  searches_with_positive_pct  scoring_fraction_pct
  T2   1     0.301110 0.000000                0.000000             7.920626                      8.894588                   15.810675              2.964321
  T2   3     0.353498 0.052388                7.495937            19.355924                     20.707530                   33.484391              8.838682
  T2   5     0.407543 0.106433               15.228888            28.756411                     30.070365                   45.082242             14.670232
  T2  10     0.528049 0.226940               32.471420            47.742369                     48.862622                   64.568647             29.012351
  T2  15     0.668617 0.367508               52.584473            62.877323                     63.479613                   76.619671             43.067230
  T2  20     0.782908 0.481799               68.937674            75.212310                     75.661484                   85.532058             56.922592
  T2  30     0.948072 0.646962               92.569878            93.676953                     93.934110                   96.878147             84.259970
  T2 ALL     1.000000 0.698890              100.000000           100.000000                    100.000000                  100.000000            100.000000
  T3   1     0.290715 0.000000                0.000000             7.313944                      8.002503                   14.398787              2.911233
  T3   3     0.343018 0.052303                7.374057            18.571429                     19.798551                   31.677332              8.683113
  T3   5     0.398817 0.108102               15.240997            27.929855                     29.209881                   43.869990             14.413952
  T3  10     0.520692 0.229978               32.423870            46.954662                     48.138544                   63.657797             28.476506
  T3  15     0.656653 0.365938               51.592477            61.402908                     62.247978                   75.362075             42.305539
  T3  20     0.771945 0.481230               67.847212            73.686912                     74.453391                   84.506568             55.966747
  T3  30     0.939455 0.648740               91.463874            92.908469                     93.069473                   96.143483             82.964650
  T3 ALL     1.000000 0.709285              100.000000           100.000000                    100.000000                  100.000000            100.000000
 T23   1     0.295921 0.000000                0.000000             7.619896                      8.450002                   15.105918              2.937572
 T23   3     0.348267 0.052346                7.434650            18.967053                     20.254524                   32.582381              8.760297
 T23   5     0.403187 0.107266               15.234977            28.346690                     29.641528                   44.477135             14.541102
 T23  10     0.524377 0.228456               32.447509            47.351906                     48.501765                   64.113988             28.742359
 T23  15     0.662645 0.366724               52.085648            62.146461                     62.865806                   75.991930             42.683442
 T23  20     0.777436 0.481515               68.389335            74.456176                     75.059410                   85.020175             56.440977
 T23  30     0.943770 0.647849               92.013723            93.296018                     93.503203                   96.511432             83.607306
 T23 ALL     1.000000 0.704079              100.000000           100.000000                    100.000000                  100.000000            100.000000

## Loss decomposition

fold  champion_ndcg  total_loss  ordering_loss  selection_loss  ordering_share_pct  selection_share_pct
  T2       0.301110    0.698890       0.226940        0.471951           32.471420            67.528580
  T3       0.290715    0.709285       0.229978        0.479308           32.423870            67.576130
 T23       0.295921    0.704079       0.228456        0.475623           32.447509            67.552491

## Incremental headroom

fold rank_interval  absolute_ndcg  total_loss_pct
  T2  Champion → 3       0.052388        7.495937
  T2         3 → 5       0.054045        7.732950
  T2        5 → 10       0.120506       17.242532
  T2       10 → 15       0.140568       20.113054
  T2       15 → 20       0.114291       16.353201
  T2       20 → 30       0.165163       23.632204
  T2      30 → ALL       0.051928        7.430122
  T3  Champion → 3       0.052303        7.374057
  T3         3 → 5       0.055799        7.866939
  T3        5 → 10       0.121876       17.182874
  T3       10 → 15       0.135960       19.168607
  T3       15 → 20       0.115292       16.254735
  T3       20 → 30       0.167510       23.616661
  T3      30 → ALL       0.060545        8.536126
 T23  Champion → 3       0.052346        7.434650
 T23         3 → 5       0.054920        7.800327
 T23        5 → 10       0.121190       17.212533
 T23       10 → 15       0.138268       19.638138
 T23       15 → 20       0.114791       16.303687
 T23       20 → 30       0.166334       23.624388
 T23      30 → ALL       0.056230        7.986277

## Positive-count segments

fold  segment  searches  share_pct  champion_ndcg  oracle_10  oracle_15  oracle_20  oracle_30  ordering_loss  selection_loss  zero_ndcg_pct  perfect_ndcg_pct
  T2   single      3172  53.239342       0.273524   0.505044   0.644388   0.762926   0.942938       0.231520        0.494956      49.495586         11.034048
  T2 multiple      2786  46.760658       0.332518   0.554242   0.696204   0.805660   0.953916       0.221724        0.445758      19.418521          1.435750
  T3   single      3199  53.873358       0.261537   0.499219   0.635198   0.754611   0.932479       0.237681        0.500781      50.078149          9.002813
  T3 multiple      2739  46.126642       0.324792   0.545773   0.681710   0.792190   0.947602       0.220981        0.454227      20.299379          1.168310
 T23   single      6371  53.555817       0.267505   0.502119   0.639774   0.758751   0.937686       0.234614        0.497881      49.788102         10.014127
 T23 multiple      5525  46.444183       0.328688   0.550043   0.689018   0.798982   0.950786       0.221356        0.449957      19.855204          1.303167

## Validation and diagnostics

```json
{
  "T2_input_valid": {
    "pass": true,
    "detail": "618995 candidates"
  },
  "T3_input_valid": {
    "pass": true,
    "detail": "628634 candidates"
  },
  "T2_controls": {
    "pass": true,
    "detail": {
      "actual": [
        618995,
        5958,
        0.30111
      ],
      "expected": [
        618995,
        5958,
        0.30111
      ]
    }
  },
  "T3_controls": {
    "pass": true,
    "detail": {
      "actual": [
        628634,
        5938,
        0.290715
      ],
      "expected": [
        628634,
        5938,
        0.290715
      ]
    }
  },
  "T23_controls": {
    "pass": true,
    "detail": {
      "actual": [
        1247629,
        11896,
        0.295921
      ],
      "expected": [
        1247629,
        11896,
        0.295921
      ]
    }
  },
  "oracle_1_equals_champion_per_search": {
    "pass": true,
    "detail": null
  },
  "oracle_all_equals_one_per_search": {
    "pass": true,
    "detail": null
  },
  "oracle_monotonic_per_search": {
    "pass": true,
    "detail": null
  },
  "oracle_not_below_champion_per_search": {
    "pass": true,
    "detail": null
  },
  "loss_decomposition_per_search": {
    "pass": true,
    "detail": null
  },
  "increments_sum_to_loss_per_search": {
    "pass": true,
    "detail": null
  },
  "T23_segment_counts": {
    "pass": true,
    "detail": {
      "single": 6371,
      "multiple": 5525
    }
  },
  "T23_mass_coverage_10": {
    "pass": true,
    "detail": {
      "actual": 0.48501765347901027,
      "previous": 0.48501765347901027
    }
  },
  "T23_mass_coverage_20": {
    "pass": true,
    "detail": {
      "actual": 0.750594098330327,
      "previous": 0.750594098330327
    }
  },
  "combined_search_weighting": {
    "pass": true,
    "detail": null
  },
  "T23_top10_positive_diagnostics": {
    "pass": true,
    "detail": {
      "no_positive_pct": 35.88601210490921,
      "all_positives_pct": 34.81002017484869
    }
  },
  "runtime_seconds": 6.771554994003964
}
```
