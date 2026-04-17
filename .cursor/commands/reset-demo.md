---
name: reset-demo
description: Remove generated demo artifacts (reports, plots, metrics, diagnostics, load_and_plot_target.py) to return the repo to a clean pre-runbook state. Use after a demo or when the user invokes /reset-demo.
---

# Reset demo artifacts

## Goal

From the **repository root**, delete generated outputs from the README runbook so the project matches a fresh starting point **before** live prompts (EDA, baseline training, diagnostics, and the `load_and_plot_target.py` exercise).

**Does not remove:** `.venv`, `data/`, `demo/`, or other source-controlled project files outside the list below.

## What gets removed

| Target | Reason |
|--------|--------|
| `src/load_and_plot_target.py` | Created during the Rules live prompt |
| `results/eda_report.md` | EDA skill / `run_eda.py` output |
| `results/metrics.json` | Baseline training output |
| `results/diagnostics/` | Model diagnostics report and figures |
| `results/figures/*.png` | EDA and ad-hoc plots (keeps `results/figures/.gitkeep` if present) |

## Steps (run these)

1. **Confirm you are at the repo root** (directory containing `README.md` and `results/`).

2. **Remove artifacts** (idempotent: safe if paths are already gone).

   ```bash
   rm -f src/load_and_plot_target.py
   rm -f results/eda_report.md
   rm -f results/metrics.json
   rm -rf results/diagnostics
   rm -f results/figures/*.png
   ```

3. **Verify**

   ```bash
   git status --short
   ```

   Expect either a clean tree or only unrelated local changes. The removed paths should not appear as tracked modifications unless you had committed demo outputs (then `git restore` those files if needed).

## Output

Summarize what was deleted (or already absent). If `git status` shows unexpected changes, call them out briefly. Do not delete `.venv` or dataset CSVs unless the user explicitly asks for a full environment reset.
