# Stage E00 — PASS

Successful run: [`20261213T140339Z-3fe235f7`](../runs/E00/20261213T140339Z-3fe235f7/run_summary.json). Only T2 was trained; T3 and T4 used immutable, validated legacy predictions. All writes were within `experiments_v4/`. No test data or submissions were accessed. No later stage was implemented.

## Champion audit

CatBoostRanker 1.2.10, classic YetiRank, 700 fixed trees, depth 7, learning rate 0.05, seed 42, CPU with four CatBoost threads. The saved model reports effective `l2_leaf_reg=9.999999683e-21` (approximately `1e-20`, not 5); it was not explicitly overridden in the legacy recipe. Other effective settings include Plain boosting, symmetric trees, MVS bootstrap (~0.8 subsample), one Newton leaf-estimation step, 254 borders, and `nan_mode=Min`. No early stopping, best-model selection, or validation set was passed to training. The saved T2 model matches the full Champion's effective parameters and ordered feature schema.

All 55 columns are numeric with no CatBoost categorical indices. The later 50-column D drops six missing flags and one duplicate overlap feature and adds two text features. It also changes IDF corpus construction, prefix normalization and feature selection. See the [feature audit](feature_pipeline_audit.md) for exact definitions and the manifest for the ordered schema and source hashes.

## Temporal validation

NDCG and differences below are reported to six decimal places. T23, T34 and T234 are out-of-fold unions, not additional training runs.

| Fold | Train days | Validation days | Rows | Evaluated groups | Expected NDCG@10 | Actual | Difference |
|---|---|---|---:|---:|---:|---:|---:|
| T2 | 0–1 | 2 | 618,995 | 5,958 | — | 0.301110 | — |
| T3 | 0–2 | 3 | 628,634 | 5,938 | 0.290715 | 0.290715 | 0.000000 |
| T4 | 0–3 | 4 | 646,811 | 6,397 | 0.299937 | 0.299937 | 0.000000 |
| T23 | T2 + T3 OOF | 2–3 | 1,247,629 | 11,896 | — | 0.295921 | — |
| T34 | T3 + T4 OOF | 3–4 | 1,275,445 | 12,335 | 0.295497 | 0.295497 | 0.000000 |
| T234 | T2 + T3 + T4 OOF | 2–4 | 1,894,440 | 18,293 | — | 0.297325 | — |

Group Holdout (0.304999) and the owner-provided public score (0.29526514 over 10,466 groups) are references, not local E00 results.

## Verification

- **19 tests passed.** Zero overlapping train/validation searches; strictly forward folds; every search belongs to a single day. Only training text fits IDF, and feature transformations never receive labels. T2 passed a 24-complete-group (693-row) smoke test and a contiguous grouping check before fitting.
- All OOF files matched the complete candidate keys and labels exactly, with no duplicate keys or nonfinite scores.
- Saved-model parity: T3 **4,470** rows and T4 **4,507** rows across 128 deterministic complete groups each. Mean and maximum absolute score differences were **0** for both; all 256 rankings matched. A separate fixture also matched all 55 original feature columns at float32 precision.
- Paired, day-stratified T34 self-comparison: 10,000 replicates, seed 42, delta **0**, 95% CI **[0, 0]**; 0 improved, 0 degraded and 12,335 unchanged.

## Resources and reproducibility

The successful fit took **376.4 s** and the full successful run **532.6 s**. Peak RSS was **2.11 GiB** (2,160 MiB). Available RAM was **7.61 GiB** at T2 feature load and **6.73 GiB** before fitting. Disk usage is about **55 MiB** for the successful run and **90 MiB** for V4 including the retained diagnostic run.

A prior attempt (`20261213T135434Z-00980df3`, 497.5 s total, 384.6 s fit) trained the same recipe but failed a post-fit comparison of in-memory parameters with serialized metadata. A diagnostic isolated CBM metadata rounding. The corrected run compares reloaded CBMs; no training settings or metric formula changed. The failed run was retained, not promoted.

The run directory contains the T2 CBM, standardized per-fold OOF CSVs, per-search CSVs, manifests, fold registry, test log and aggregate metrics. See the [reproduction instructions](../README.md). The checkout exposed an empty `.git` directory, so Git status was unavailable; read-only input hashes were verified against the run manifest. The source timing of precomputed user histories cannot be independently audited without raw event timestamps.
