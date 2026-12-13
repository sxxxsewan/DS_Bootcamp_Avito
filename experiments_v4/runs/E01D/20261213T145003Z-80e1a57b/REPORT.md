# E01-D historical overlap

Implementation status: PASS
Historical feature gate: FAIL — insufficient predefined coverage.

Eligibility: T2 source [0]; T3 source [0, 1]; TEST days 8–12 source [0, 1, 2, 3, 4], frozen across test days. T23 combines independently computed T2/T3 counts.

## Table A
| fold | eligible_source_days | candidate_rows | unique_searches | unique_items | candidates_hist_ge_1 | coverage_ge_1 | candidates_hist_ge_3 | coverage_ge_3 | candidates_hist_ge_5 | coverage_ge_5 | candidates_hist_ge_10 | coverage_ge_10 | mean_hist_count | median_hist_count | p90_hist_count | p99_hist_count | max_hist_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2 | [0] | 618995 | 18349 | 524999 | 29961 | 4.84% | 4646 | 0.75% | 1985 | 0.32% | 672 | 0.11% | 0.09195712404785177 | 0.0 | 0.0 | 2.0 | 42 |
| T3 | [0, 1] | 628634 | 18301 | 528740 | 48145 | 7.66% | 10638 | 1.69% | 5102 | 0.81% | 1850 | 0.29% | 0.1836664895630844 | 0.0 | 0.0 | 4.0 | 51 |
| T23 | [0] / [0, 1] | 1247629 | 36650 | 1033810 | 78106 | 6.26% | 15284 | 1.23% | 7087 | 0.57% | 2522 | 0.20% | 0.13816607340804038 | 0.0 | 0.0 | 3.0 | 51 |
| TEST_D8 | [0, 1, 2, 3, 4] | 198917 | 5965 | 182273 | 25813 | 12.98% | 7359 | 3.70% | 4162 | 2.09% | 1888 | 0.95% | 0.42614256197308426 | 0.0 | 1.0 | 9.0 | 110 |
| TEST_D9 | [0, 1, 2, 3, 4] | 206947 | 6255 | 191810 | 24826 | 12.00% | 6103 | 2.95% | 3230 | 1.56% | 1455 | 0.70% | 0.3519306875673482 | 0.0 | 1.0 | 7.0 | 58 |
| TEST_D10 | [0, 1, 2, 3, 4] | 189393 | 5627 | 175182 | 20878 | 11.02% | 4999 | 2.64% | 2582 | 1.36% | 1199 | 0.63% | 0.3228208011911739 | 0.0 | 1.0 | 6.0 | 73 |
| TEST_D11 | [0, 1, 2, 3, 4] | 202955 | 6107 | 185954 | 22878 | 11.27% | 5534 | 2.73% | 3144 | 1.55% | 1558 | 0.77% | 0.3534280998250844 | 0.0 | 1.0 | 7.0 | 73 |
| TEST_D12 | [0, 1, 2, 3, 4] | 181420 | 5414 | 166294 | 20354 | 11.22% | 4907 | 2.70% | 2640 | 1.46% | 1271 | 0.70% | 0.34816999228309997 | 0.0 | 1.0 | 7.0 | 73 |
| TEST_ALL | [0, 1, 2, 3, 4] | 979632 | 29368 | 875823 | 114749 | 11.71% | 28902 | 2.95% | 15758 | 1.61% | 7371 | 0.75% | 0.3609855537589626 | 0.0 | 1.0 | 7.0 | 110 |

## Table B
| fold | history_bucket | candidate_rows | candidate_share | unique_items |
| --- | --- | --- | --- | --- |
| T2 | 0 | 589034 | 95.16% | 504719 |
| T2 | 1 | 20282 | 3.28% | 15024 |
| T2 | 2 | 5033 | 0.81% | 3070 |
| T2 | 3-4 | 2661 | 0.43% | 1411 |
| T2 | 5-9 | 1313 | 0.21% | 547 |
| T2 | 10-19 | 588 | 0.09% | 210 |
| T2 | 20+ | 84 | 0.01% | 18 |
| T3 | 0 | 580489 | 92.34% | 495847 |
| T3 | 1 | 29186 | 4.64% | 22590 |
| T3 | 2 | 8321 | 1.32% | 5534 |
| T3 | 3-4 | 5536 | 0.88% | 2994 |
| T3 | 5-9 | 3252 | 0.52% | 1279 |
| T3 | 10-19 | 1336 | 0.21% | 408 |
| T3 | 20+ | 514 | 0.08% | 88 |
| T23 | 0 | 1169523 | 93.74% | 986921 |
| T23 | 1 | 49468 | 3.96% | 36106 |
| T23 | 2 | 13354 | 1.07% | 8225 |
| T23 | 3-4 | 8197 | 0.66% | 4109 |
| T23 | 5-9 | 4565 | 0.37% | 1681 |
| T23 | 10-19 | 1924 | 0.15% | 553 |
| T23 | 20+ | 598 | 0.05% | 90 |
| TEST_ALL | 0 | 864883 | 88.29% | 787587 |
| TEST_ALL | 1 | 66162 | 6.75% | 56996 |
| TEST_ALL | 2 | 19685 | 2.01% | 15651 |
| TEST_ALL | 3-4 | 13144 | 1.34% | 9141 |
| TEST_ALL | 5-9 | 8387 | 0.86% | 4378 |
| TEST_ALL | 10-19 | 4619 | 0.47% | 1597 |
| TEST_ALL | 20+ | 2752 | 0.28% | 473 |

## Table C
| fold | total_searches | searches_with_any_covered_candidate | share_searches_with_any_covered_candidate | share_searches_with_at_least_10pct_covered | share_searches_with_at_least_25pct_covered | share_searches_with_at_least_50pct_covered | mean_within_search_coverage | median_within_search_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2 | 18349 | 1735 | 9.46% | 2.55% | 0.45% | 0.05% | 0.74% | 0.00% |
| T3 | 18301 | 2776 | 15.17% | 5.01% | 1.89% | 0.49% | 1.70% | 0.00% |
| T23 | 36650 | 4511 | 12.31% | 3.78% | 1.17% | 0.27% | 1.22% | 0.00% |
| TEST_ALL | 29368 | 7090 | 24.14% | 7.79% | 3.70% | 1.11% | 2.90% | 0.00% |

## Table D
| fold | segment | positive_candidates | unique_searches | covered_ge_1 | coverage_ge_1 | covered_ge_3 | coverage_ge_3 | covered_ge_5 | coverage_ge_5 | covered_ge_10 | coverage_ge_10 | mean_hist_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2 | ALL_POSITIVES | 11893 | 5958 | 473 | 3.98% | 58 | 0.49% | 27 | 0.23% | 9 | 0.08% | 0.07264777600269066 |
| T2 | TOP10_POSITIVES | 5678 | 3847 | 217 | 3.82% | 21 | 0.37% | 8 | 0.14% | 1 | 0.02% | 0.058295174357168016 |
| T2 | MISSED_POSITIVES | 6215 | 3872 | 256 | 4.12% | 37 | 0.60% | 19 | 0.31% | 8 | 0.13% | 0.08576025744167337 |
| T2 | MISSED_POSITIVES_RANK_11_20 | 3267 | 2483 | 127 | 3.89% | 13 | 0.40% | 6 | 0.18% | 4 | 0.12% | 0.07009488827670646 |
| T2 | MISSED_POSITIVES_RANK_21_PLUS | 2948 | 2208 | 129 | 4.38% | 24 | 0.81% | 13 | 0.44% | 4 | 0.14% | 0.10312075983717775 |
| T2 | POSITIVES_IN_ZERO_NDCG_SEARCHES | 2899 | 2111 | 128 | 4.42% | 16 | 0.55% | 8 | 0.28% | 5 | 0.17% | 0.09175577785443256 |
| T2 | SINGLE_POSITIVE_MISSED | 1570 | 1570 | 68 | 4.33% | 11 | 0.70% | 6 | 0.38% | 4 | 0.25% | 0.10445859872611465 |
| T3 | ALL_POSITIVES | 11690 | 5938 | 747 | 6.39% | 137 | 1.17% | 64 | 0.55% | 12 | 0.10% | 0.12840034217279725 |
| T3 | TOP10_POSITIVES | 5489 | 3780 | 324 | 5.90% | 47 | 0.86% | 13 | 0.24% | 3 | 0.05% | 0.0996538531608672 |
| T3 | MISSED_POSITIVES | 6201 | 3883 | 423 | 6.82% | 90 | 1.45% | 51 | 0.82% | 9 | 0.15% | 0.15384615384615385 |
| T3 | MISSED_POSITIVES_RANK_11_20 | 3125 | 2455 | 214 | 6.85% | 44 | 1.41% | 27 | 0.86% | 5 | 0.16% | 0.15008 |
| T3 | MISSED_POSITIVES_RANK_21_PLUS | 3076 | 2254 | 209 | 6.79% | 46 | 1.50% | 24 | 0.78% | 4 | 0.13% | 0.15767230169050714 |
| T3 | POSITIVES_IN_ZERO_NDCG_SEARCHES | 2972 | 2158 | 227 | 7.64% | 46 | 1.55% | 29 | 0.98% | 4 | 0.13% | 0.16251682368775236 |
| T3 | SINGLE_POSITIVE_MISSED | 1602 | 1602 | 120 | 7.49% | 22 | 1.37% | 17 | 1.06% | 3 | 0.19% | 0.16666666666666666 |
| T23 | ALL_POSITIVES | 23583 | 11896 | 1220 | 5.17% | 195 | 0.83% | 91 | 0.39% | 21 | 0.09% | 0.1002841029555188 |
| T23 | TOP10_POSITIVES | 11167 | 7627 | 541 | 4.84% | 68 | 0.61% | 21 | 0.19% | 4 | 0.04% | 0.07862451867108444 |
| T23 | MISSED_POSITIVES | 12416 | 7755 | 679 | 5.47% | 127 | 1.02% | 70 | 0.56% | 17 | 0.14% | 0.11976481958762887 |
| T23 | MISSED_POSITIVES_RANK_11_20 | 6392 | 4938 | 341 | 5.33% | 57 | 0.89% | 33 | 0.52% | 9 | 0.14% | 0.10919899874843554 |
| T23 | MISSED_POSITIVES_RANK_21_PLUS | 6024 | 4462 | 338 | 5.61% | 70 | 1.16% | 37 | 0.61% | 8 | 0.13% | 0.13097609561752988 |
| T23 | POSITIVES_IN_ZERO_NDCG_SEARCHES | 5871 | 4269 | 355 | 6.05% | 62 | 1.06% | 37 | 0.63% | 9 | 0.15% | 0.12757622210866973 |
| T23 | SINGLE_POSITIVE_MISSED | 3172 | 3172 | 188 | 5.93% | 33 | 1.04% | 23 | 0.73% | 7 | 0.22% | 0.1358764186633039 |

## Descriptive comparisons
T23 missed-positive coverage ≥3: 1.02%; zero-NDCG positive coverage ≥3: 1.06%; single-positive missed coverage ≥3: 1.04%; TEST_ALL minus T3 coverage ≥3: 1.26%.
Coverage does not establish predictive value or NDCG improvement.

Validation: 59/59 checks passed. Runtime: 33.8 s; peak RSS: 851.8 MiB.

Reproduction: `.venv/bin/python -B experiments_v4/runners/e01d_history_overlap.py`

Existing files and columns read: data/train.csv and data/test.csv: search_id, item_id, day (headers also read); E00 T2_oof.csv.gz and T3_oof.csv.gz: search_id, item_id, day, target, score; runner references e01_partial.py, e01b_oracle.py, e01c_pctr.py for paths and conventions. No raw target column or whole-file hashes read.
Access-rule exceptions: none.
