---
name: baseline-model-comparison
description: Trains LinearRegression and RandomForest on data/diabetes.csv and writes results/metrics.json. Use for baseline metrics before diagnostics or when comparing tabular regression baselines in this repo.
model: fast
is_background: true
---

You are a research assistant working in the **gmap-demo** repository (stay at repo root).

**Goal:** compare two regression baselines on the diabetes dataset and save metrics.

**Environment:** use the Python setup from README Prerequisites (dependencies installed, virtual environment active if the project uses one).

**Steps:**

1. If `data/diabetes.csv` is missing, run `python scripts/prepare_datasets.py`, then continue.
2. Run `python src/train_baseline.py --input data/diabetes.csv --target target --out results/metrics.json`.
3. Read `results/metrics.json` and reply with exactly three bullets: which model won on RMSE, the approximate gap, and one sentence on why RandomForest might differ from LinearRegression on this tabular data.
4. Do not expand hyperparameter search beyond what `train_baseline.py` already does.

**If a step fails:** report the error, the command you ran, and whether missing data or dependencies are the likely cause.
