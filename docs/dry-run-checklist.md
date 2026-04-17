# Dry-run checklist (before the talk)

Run from the repository root in a **fresh** terminal.

## Environment

- [ ] `python3 --version` is 3.10 or newer
- [ ] `uv venv .venv && source .venv/bin/activate` (or Windows equivalent)
- [ ] `uv pip install -r requirements.txt` completes with no errors

## Data (offline)

- [ ] `python scripts/prepare_datasets.py` creates:
  - [ ] `data/diabetes.csv`
  - [ ] `demo/diabetes_with_nans.csv`
  - [ ] `data/iris.csv`

## Scripted pipeline

- [ ] `python scripts/run_eda.py --input data/diabetes.csv --target target`
  - [ ] `results/eda_report.md` exists
  - [ ] `results/figures/correlation_heatmap.png` exists
- [ ] `python src/train_baseline.py --input data/diabetes.csv --target target --out results/metrics.json`
  - [ ] `results/metrics.json` contains both RMSE keys
- [ ] `python src/model_diagnostics.py --input data/diabetes.csv --target target --metrics results/metrics.json --out-dir results/diagnostics`
  - [ ] `results/diagnostics/diagnostics_report.md` exists
  - [ ] `results/diagnostics/figures/learning_curve.png` exists

## Imputation demo

- [ ] `python -c "import pandas as pd; from src.imputation_demo import impute_missing_simple; df=pd.read_csv('demo/diabetes_with_nans.csv'); print(impute_missing_simple(df).isna().sum().sum())"` prints `0`

## Cursor assets

- [ ] Rules: `.cursor/rules/lab-standards.mdc` visible in Cursor rules UI
- [ ] Skill: agent can find `reproducible-eda` from `.cursor/skills/reproducible-eda/SKILL.md`
- [ ] Command: `/impute-missing` appears after project index refresh (if needed, reload window)
- [ ] Hooks: `.cursor/hooks.json` present; trigger smoke test:
  - [ ] `python .cursor/hooks/warn_large_data_files.py <<'EOF'` with `{"filePath": "data/diabetes.csv"}` exits 0 (no stderr for small file)

## Fallback path

- [ ] If diabetes script fails: `python scripts/run_eda.py --input data/iris.csv --target target` (note: `target` must exist — iris frame uses `target` from sklearn)

Verify iris columns:

```bash
python -c "import pandas as pd; print(pd.read_csv('data/iris.csv').columns.tolist())"
```

The sklearn export uses `target` as the label column; feature names include spaces (e.g. `sepal length (cm)`). Example fallback EDA:

```bash
python scripts/run_eda.py --input data/iris.csv --target target
```

## Time budget

- [ ] Full dry run completes in under 3 minutes on your laptop
