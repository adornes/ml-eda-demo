---
name: reproducible-eda
description: Runs a standardized exploratory data analysis for a CSV — schema, missingness, correlations, top-feature plots, and a markdown report under results/. Use when the user asks for EDA, exploratory analysis, data profiling, or to understand correlations before modeling.
---

# Reproducible EDA

## When to use

Apply when the user wants **EDA**, **profiling**, **correlation analysis**, or **baseline visual summaries** for a rectangular dataset stored as CSV.

## Instructions

1. Confirm the **input CSV path** and the **target column name** (regression or classification).
2. Prefer the repo script for deterministic output:

   ```bash
   python scripts/run_eda.py --input <path/to.csv> --target <target_column>
   ```

3. After the script runs, open and summarize:

   - `results/eda_report.md`
   - Plots in `results/figures/`

4. If the user only wants a lighter pass (no files), still follow **lab standards** (pandas + seaborn + pathlib) in any code you write.

5. If the dataset has missing values, mention that `/impute-missing` (project command) is the intended next step for median/mode imputation code.

## Expected artifacts

- `results/eda_report.md` — narrative + small tables
- `results/figures/correlation_heatmap.png`
- `results/figures/target_distribution.png`
- `results/figures/top_feature_scatter_1.png` … up to 3 plots

## Fallback

If `scripts/run_eda.py` is missing or fails, generate equivalent code inline, but keep outputs in the same `results/` locations.
