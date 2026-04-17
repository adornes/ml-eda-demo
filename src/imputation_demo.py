"""Small demo module for median/mode imputation (used with /impute-missing)."""

from __future__ import annotations

import pandas as pd


def impute_missing_simple(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values using median (numeric) and first mode (non-numeric).

    Args:
        df: Input dataframe (not mutated).

    Returns:
        New dataframe without missing values in imputed columns.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            median = out[col].median()
            out[col] = out[col].fillna(median)
        else:
            mode = out[col].mode(dropna=True)
            fill = mode.iloc[0] if not mode.empty else ""
            out[col] = out[col].fillna(fill)
    return out
