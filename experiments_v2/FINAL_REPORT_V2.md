# ML Ranking V2 Final Report

## Decision

The Champion CatBoostRanker YetiRank model is preserved. No experimental result had a 95% paired-bootstrap confidence interval excluding zero against the Champion, so there is no confirmed replacement.

- Champion architecture: CatBoostRanker YetiRank
- Champion parameters: depth=7, learning_rate=0.05, iterations=700
- Independent v2 model copy: `experiments_v2/models/catboost_ranker_v2_champion.cbm`
- Separate v2 submission: `experiments_v2/submission_v2.csv`
- Packed v2 submission: `experiments_v2/submission_v2-top10.txt`

## Methodology

- Three temporal folds:
  - Fold 1: train days 0-1, validation day 2
  - Fold 2: train days 0-2, validation day 3
  - Fold 3: train days 0-3, validation day 4
- Group Holdout remains auxiliary.
- All folds were checked for overlap of `search_id`; no overlap exists.
- Metric: gain 0/1/3, NDCG@10, lexicographic string `item_id` tie-breaking.
- Groups with IDCG=0 are excluded.
- Paired bootstrap uses `search_id` groups with 10,000 resamples.
- CatBoost early stopping uses `NDCG:top=10;type=Base;denominator=LogPosition`.

## Core CatBoostRanker results

| Experiment | Fold | NDCG@10 | vs Champion | 95% CI | Best iteration |
|---|---|---:|---:|---:|---:|
| Classic YetiRank, D | Fold 1 | 0.304144 | N/A | N/A | 409 |
| Classic YetiRank, D | Fold 2 | 0.292791 | +0.002076 | [-0.001273, 0.005425] | 450 |
| Classic YetiRank, D | Fold 3 | 0.300655 | +0.000718 | [-0.002349, 0.003797] | 488 |
| Matched temporal folds 2-3 | OOF | 0.296869 | +0.001372 | [-0.000855, 0.003616] | median 469 |

The median stable early-stopping iteration across all three folds is 450. This median was saved in the fold-family analysis but is not selected as a confirmed replacement because the paired confidence interval includes zero.

## Training variants

| Hypothesis | Fold 3 NDCG@10 | Result |
|---|---:|---|
| All training groups | 0.300655 | Baseline for variant comparison |
| Positive-sum groups only | 0.299133 | Lower by 0.001522; not a consistent improvement |
| YetiRank NDCG mode | 0.299919 | Lower than Classic YetiRank |
| Relevance 0/1/2 | 0.300481 | CI includes zero |
| Relevance 0/1/5 | 0.298882 | Lower than 0/1/3 |
| Day feature included | 0.300655 | Reference |
| Day feature omitted | 0.300417 | No confirmed benefit |

## Feature ablations

| Feature group | Fold 3 NDCG@10 | vs Champion | 95% CI |
|---|---:|---:|---:|
| Champion D | 0.300655 | - | - |
| Group-relative features | 0.300957 | +0.001020 | [-0.002646, 0.004591] |
| Char 3/4-gram Jaccard and BM25 | 0.301872 | +0.001935 | [-0.001350, 0.005242] |
| Duplicate features | 0.298384 | -0.001553 | [-0.005109, 0.002028] |

The text feature and group-relative feature variants have the largest one-fold signals, but both confidence intervals include zero. Duplicate features do not warrant inclusion.

## Feature implementation

Restored or corrected infrastructure includes:

- query-corpus IDF and separate title-corpus IDF
- normalized IDF weighted overlap
- `has_common_number`
- char 3-gram Jaccard
- char 4-gram Jaccard
- BM25
- bigram overlap
- `min_match_pos`
- `query_in_title`
- `title_token_count`
- `query_token_count`
- `title_idf_sum`
- duplicate title count and duplicate price/pCTR ranks
- cache for repeated query/title pairs

Constant and duplicate feature selection is available in `base_feature_columns`.

## Failed or inconclusive hypotheses

- Positive-only training
- YetiRank NDCG mode
- 0/1/2 and 0/1/5 training relevance
- Removing `day`
- Duplicate features
- Group-relative features on a single fold
- Text char/BM25 features on a single fold

No ensemble was promoted because the standalone CatBoost candidate did not have a confidence interval excluding zero. The reserved classifier, blend, and LightGBM runners do not overwrite existing artifacts and can be used for later independent validation.

## Final solution

The final v2 solution remains the existing Champion CatBoostRanker YetiRank. It is preserved independently under `experiments_v2/`; `submission_v2.csv` and `submission_v2-top10.txt` are separate copies of the Champion submission. All original Champion paths remain unchanged.

## Validation artifacts

- Experiment registry: `experiments_v2/experiment_results.csv`
- Models: `experiments_v2/models/`
- Predictions: `experiments_v2/validation_predictions/`
- Configurations: `experiments_v2/configs/`
- Reusable runner: `experiments_v2/run_ranker.py`
- LightGBM runner: `experiments_v2/run_lightgbm.py`
- Classifier runner: `experiments_v2/run_classifier.py`
- Leakage-safe blend evaluator: `experiments_v2/evaluate_blends.py`
- Methodology unit tests: `experiments_v2/test_methodology.py`
