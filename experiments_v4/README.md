# E00 — Champion reproduction

Use the project's existing `.venv`. From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=experiments_v4 .venv/bin/python -B -m unittest discover -s experiments_v4/tests -v
PYTHONHASHSEED=42 .venv/bin/python -B experiments_v4/runners/e00.py
```

The runner resolves all paths relative to itself. From another directory, use absolute paths to `.venv/bin/python` and `experiments_v4/runners/e00.py`. Run one instance at a time. It executes the tests, audits the stored Champion and saved temporal models, validates and evaluates T3/T4 and their union, checks bootstrapped self-comparison and legacy prediction parity, and **only then** trains T2. `--verify-only` skips T2 and marks the run incomplete. It does not access test data or submissions.

Each invocation uses a fresh `runs/E00/<id>/`. `run_summary.json` records status, metrics, memory headroom checks, peak RSS, run and fit times, and parity. Other artifacts include `champion_manifest.json`, `champion_features.json`, `fold_registry.json`, compressed per-fold OOF and per-search CSVs, and (on success) `T2_champion.cbm`. Read identifier columns as strings with default NA recognition disabled for OOF files; use `day` and `target` as integers. Blank per-search `ndcg` cells denote zero IDCG and are excluded from the aggregate. T23/T34/T234 concatenate disjoint OOF validation folds and are not additional training runs.

The runner reloads the saved T2 CBM before it compares effective settings to the saved Champion. This avoids comparing full-precision in-memory parameter values against values rounded by CBM serialization. Scores in the T2 OOF file come from the reloaded model.

The training gate checks OS/cgroup available memory before loading features and again before fitting. The load estimate covers about two million T2 raw rows, split/transform buffers, string data and the numeric model matrix; the pre-fit estimate is additional headroom for CatBoost CPU quantization, histograms and ranking state. Actual RSS is measured separately. CatBoost writes no training logs; Python bytecode is disabled and temp paths are redirected to `cache/`.
