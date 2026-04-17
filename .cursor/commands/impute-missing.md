---
name: impute-missing
description: Generate pandas code to impute missing values (median for numeric, mode for categorical). Use when cleaning a DataFrame or when the user invokes /impute-missing on selected code.
---

# Impute missing values

## Goal

Produce **copy-safe** pandas code that:

- For **numeric** columns: fill NaNs with the **median** (computed on the training slice if the user is modeling; default to full-frame median for simple demos).
- For **non-numeric / categorical** columns: fill NaNs with the **mode** (first mode if ties).

## Steps

1. Assume a DataFrame named `df` unless the selection clearly uses another name.
2. Use `df.copy()` before mutating when the user cares about preserving the original object.
3. Use `pd.api.types.is_numeric_dtype` to branch column-wise.
4. For mode: use `.mode(dropna=True).iloc[0]` inside a try/except or guard empty modes.
5. Return a short **rationale** comment block above the code (why median/mode).
6. Follow project **lab standards**: prefer `pathlib` in surrounding scripts, Google-style docstrings if you wrap logic in a function.

## Output shape

Return:

1. A small markdown heading `## Imputation snippet`
2. A fenced `python` code block with the imputation logic
3. One bullet list of caveats (e.g., leakage if imputing on full data before CV — keep to one sentence for demos)

Do not execute shell commands unless the user asked to run code.
