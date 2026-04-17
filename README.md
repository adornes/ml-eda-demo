# Reproducible Research Pipeline (Cursor demo)

Hands-on demo for **Data Science students and researchers**: lab standards (Rules), repeatable workflows (Skills), one-shot helpers (Commands), parallel work (Subagents), guardrails (Hooks), and team packaging (Marketplace story).

Open this folder in **Cursor** to load project Rules, Skills, Commands, Hooks, and Subagents (`.cursor/agents/`).

## Prerequisites

- Python 3.10+
- Cursor

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_datasets.py
```

All datasets are generated **offline** from `scikit-learn` (no download step during the talk).

## Datasets (low surprise)

| File | Use |
|------|-----|
| [`data/diabetes.csv`](data/diabetes.csv) | Primary regression demo; numeric features + `target`. |
| [`demo/diabetes_with_nans.csv`](demo/diabetes_with_nans.csv) | Same rows with **controlled** missing values for imputation demo. |
| [`data/iris.csv`](data/iris.csv) | Fast fallback classification set if you need a shorter path. |

## 50-minute runbook

### 0–5 min — Framing

- Pain: messy notebooks, inconsistent plotting, unreproducible paths, accidental huge data commits.
- Promise: encode standards once; reuse everywhere.

### 5–15 min — Rules (`.cursor/rules/`)

Project rule: [`lab-standards.mdc`](.cursor/rules/lab-standards.mdc).

**Live prompts (examples):**

1. “Add `src/load_and_plot_target.py` that loads `data/diabetes.csv` and plots the distribution of `target`”
2. In a new chat, attach `load_and_plot_target.py` and prompt “Add a function summarize_frame”

Watch the agent follow **pandas** + **seaborn** + **whitegrid**, **pathlib**, and docstring conventions without repeating them in every prompt.

### 15–25 min — Skills (`.cursor/skills/`)

Skill: [`reproducible-eda`](.cursor/skills/reproducible-eda/SKILL.md).

**Live prompt:** “Run the reproducible EDA workflow on `data/diabetes.csv` with target column `target`.”

Expected artifacts (after agent runs the scripted pipeline):

- `results/eda_report.md`
- `results/figures/*.png`

You can also run the script directly:

```bash
python scripts/run_eda.py --input data/diabetes.csv --target target
```

### 25–33 min — Commands (`.cursor/commands/`)

- `/start-local` → [`.cursor/commands/start-local.md`](.cursor/commands/start-local.md) — set up `.venv` with `uv` and install `requirements.txt`.
- `/reset-demo` → [`.cursor/commands/reset-demo.md`](.cursor/commands/reset-demo.md) — delete generated runbook artifacts (`results/eda_report.md`, `results/metrics.json`, `results/figures/*.png`, `results/diagnostics/`, and `src/load_and_plot_target.py`) so the next session starts clean; keeps `.venv` and datasets.

**Live flow:** From a fresh terminal at repo root, run `/start-local` to verify Python version, create `.venv` with `uv`, and install `requirements.txt`.

**After-demo cleanup:** Run `/reset-demo` (or the `rm` steps in that command) before the next presentation so EDA reports, plots, metrics, diagnostics, and the optional `load_and_plot_target.py` script are gone.

Sanity check:

```bash
python3 --version
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 33–43 min — Subagents (`.cursor/agents/`)

Project-defined subagents use YAML frontmatter (`name`, `description`, optional `model`, `is_background`, etc.) per [Cursor Subagents](https://cursor.com/docs/subagents). Both below use **`is_background: true`** so they match a “start and keep teaching” live flow.

1. **Baseline comparison** — [`.cursor/agents/baseline-model-comparison.md`](.cursor/agents/baseline-model-comparison.md)  
   Invoke with `/baseline-model-comparison` or ask Agent to run that subagent. Produces `results/metrics.json` (LinearRegression vs RandomForest RMSE).

2. **Model diagnostics** — [`.cursor/agents/model-diagnostics.md`](.cursor/agents/model-diagnostics.md)  
   Invoke with `/model-diagnostics` (or natural language). Requires `results/metrics.json`. Produces `results/diagnostics/diagnostics_report.md` and plots under `results/diagnostics/figures/`.

**Live prompt:** Perform baseline training. Once results/metrics.json exists, start the diagnostics.

Verify:

```bash
python src/train_baseline.py --input data/diabetes.csv --target target --out results/metrics.json
cat results/metrics.json

python src/model_diagnostics.py --input data/diabetes.csv --target target --metrics results/metrics.json --out-dir results/diagnostics
cat results/diagnostics/diagnostics_report.md
```

### 43–48 min — Hooks (`.cursor/hooks.json`)

Hook script: [`.cursor/hooks/warn_large_data_files.py`](.cursor/hooks/warn_large_data_files.py)

**Live:** Explain that saving or generating a very large CSV under `data/` prints a **stderr warning** from the hook (fail-open if hook input shape changes).

Trigger a dry run:

```bash
python .cursor/hooks/warn_large_data_files.py <<'EOF'
{"filePath": "data/diabetes.csv"}
EOF
```

### 48–50 min — Marketplace (packaging story)

A research group can ship the same bundle (rules + skills + commands + hooks) as a **Cursor plugin** so new students get one install instead of a zip of markdown files. See **Marketplace packaging checklist** below.

## Marketplace packaging checklist

- [ ] Single folder or repo with `.cursor/rules/*.mdc`, `.cursor/skills/*/SKILL.md`, `.cursor/commands/*.md`, `.cursor/agents/*.md` (optional subagents), optional `.cursor/hooks.json` + hook scripts.
- [ ] Pin Python deps in `requirements.txt` and document `prepare_datasets.py` in README.
- [ ] Smoke test: fresh venv, `pip install -r requirements.txt`, `python scripts/prepare_datasets.py`, `python scripts/run_eda.py ...`, `python src/train_baseline.py ...`, `python src/model_diagnostics.py ...` (after metrics exist).
- [ ] Publish via your org’s **Cursor Marketplace** / internal plugin distribution (policy-dependent).

## Dry-run checklist (before presenting)

See [`docs/dry-run-checklist.md`](docs/dry-run-checklist.md).

## License

Demo / educational use.
