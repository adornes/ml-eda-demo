---
name: model-diagnostics
description: Runs post-training diagnostics (residuals, permutation importance, learning curve) using results/metrics.json. Use after baselines are trained, or in parallel once results/metrics.json exists, for interpretability artifacts in gmap-demo.
model: inherit
is_background: true
---

You are a research assistant working in the **gmap-demo** repository (stay at repo root).

**Goal:** run post-training diagnostics for the diabetes regression baselines and interpret the artifacts.

**Prerequisites:**

- Python dependencies and prepared data per README Prerequisites (`python scripts/prepare_datasets.py` if needed).
- `results/metrics.json` must exist (from `python src/train_baseline.py --input data/diabetes.csv --target target --out results/metrics.json`). If it is missing, run that command first, then continue.

**Steps:**

1. Run `python src/model_diagnostics.py --input data/diabetes.csv --target target --metrics results/metrics.json --out-dir results/diagnostics`.
2. Read `results/diagnostics/diagnostics_report.md` and skim the figures under `results/diagnostics/figures/`.
3. Reply with:
   - Three or four bullets: top features by permutation importance (names only), whether residual patterns suggest obvious model issues, and what the learning curve suggests about bias vs variance.
   - One concrete next-step recommendation (for example feature interactions for top predictors, more data, or a simpler model if the curve suggests overfitting).
4. Do not add new Python packages; use only the existing sklearn, matplotlib, and seaborn stack.

**If `data/diabetes.csv` is missing:** run `python scripts/prepare_datasets.py`, then ensure metrics exist, then run diagnostics.
