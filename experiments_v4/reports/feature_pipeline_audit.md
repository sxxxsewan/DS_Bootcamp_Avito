# E00 — Champion feature pipeline audit

## Evidence and reconstruction

- The full Champion CBM is authoritative for the **ordered 55-column numeric model input**. Both temporal CBMs have precisely the same ordered schema and no categorical-feature indices. `category` and `location_id` are numeric, not CatBoost categoricals. `champion_features.json` records the order without inferring definitions from names.
- Current `src/solution.py` is the later builder. The historical notebook imports `src.solution`, which no longer contains the original builder. The narrow source used for reconstruction is the archived `experiments_v2/solution_pre_v2.py` (`tokenize`, `fit_idf`, `build_features`, `base_feature_columns`, and the ranker-only recipe); its runner was not executed. `champion_manifest.json` preserves both source hashes and the full/legacy model metadata. The V4 port does not import either legacy runner or need their unrelated model dependencies.
- The base block is 16 numeric CSV columns, with `day` retained. The adapter excludes IDs and raw text from model inputs and rejects a `target` column. It does not perform constant or duplicate feature selection. The model's stored schema supplies the output order, including the order of the group-relative features.
- Numeric transforms: clipped nonnegative `log1p` price/age; raw missing indicators for price/age and the user/history fields; recent-item presence from nonmissing item recency; item/category recency missing filled with `-1` then clipped at zero before `log1p`. Interaction operands for views and price preference use zero when missing. Raw numeric missingness otherwise remains missing; infinities are mapped to NaN (CatBoost `nan_mode=Min`).
- Within a complete search: descending dense pCTR/price ranks; ascending average fractional pCTR rank; price divided by search median/mean; age divided by search median; pCTR minus search mean and divided by search max; candidate count and sample standard deviations (`ddof=1`) of price/pCTR. Zero denominators become missing; singleton standard deviations remain missing. No statistics are shared across searches.
- Text: missing query/title become empty; tokens are case-folded Unicode alphanumeric runs, excluding underscore, and represented as sets. Count overlap, query coverage and Jaccard (zero for empty denominator); `common_alnum_count` duplicates `common_token_count` intentionally. Number overlap uses the archived digit/decimal regex. Exact match collapses whitespace and strips ends; prefix similarity uses the uncollapsed case-folded strings and divides common-prefix length by the shorter length (zero if empty).
- IDF is fitted only on the current fold's training query/title. One shared counter sees unique **raw** documents independently per column; nonempty token sets contribute once per document, including separately if the same raw string occurs in both columns. Known weight is `log((N + 1)/(df + 1)) + 1`, fallback `log(N + 1)`. Overlap sums these weights on shared tokens. Features use float64 numeric arithmetic and are emitted as a compact float32 matrix at the CatBoost float-feature boundary.

## Differences from later 50-column D

Verified using the three saved V2 `cb_classic_D_original` schemas (same difference for all three):

| Only in the original 55 | Only in later D |
|---|---|
| `price_missing`, `item_age_missing`, `user_history_present_missing`, `user_views_7d_missing`, `user_item_views_7d_missing`, `user_logcat_views_7d_missing`, `common_alnum_count` | `has_common_number`, `title_idf_sum` |

The later `src/solution.py` skips within-search feature families when the training groups show no within-search variation, deduplicates/filters numeric features on the training frame (including constants), uses separate query/title IDF corpora with unique normalized documents and a `+1` fallback, and computes prefixes on whitespace-normalized text. Thus even some shared names differ semantically. The later early-stopping training recipe is not the fixed-700 Champion.

## Behavioral verification

An independent read-only call to the archived builder matched all 55 adapter columns exactly after float32 conversion on a fixture covering missing inputs, zero denominators, singleton searches, unknown tokens, whitespace, case and numbers. The fitted IDF dictionary and fallback also matched exactly (`feature_oracle_check.log`).

The runner fits only on the appropriate historical training text and selects 128 deterministic complete validation groups per saved temporal model. It checks exact candidate alignment to `train.csv`, compares scores against the saved predictions (absolute tolerance `1e-10`), and requires complete ranking agreement under official score/item-ID ordering for every sampled group. It also verifies fixed-700 training provenance from model metadata and the legacy results registry. Numerical outcomes are in `run_summary.json` and the E00 report. The verification is sampled, not a full feature-by-feature replay of every validation row. The source age of precomputed user-history inputs cannot be audited without underlying event timestamps.
