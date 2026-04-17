#!/usr/bin/env python3
"""Export sklearn toy datasets to CSV for offline demos (no network)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris


def inject_missing_values(df: pd.DataFrame, target_col: str, seed: int = 42) -> pd.DataFrame:
    """Inject a small, reproducible fraction of NaNs into non-target columns."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    feature_cols = [c for c in out.columns if c != target_col]
    for col in feature_cols:
        mask = rng.random(len(out)) < 0.05
        out.loc[mask, col] = np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root (default: repo root).",
    )
    args = parser.parse_args()
    root: Path = args.root
    data_dir = root / "data"
    demo_dir = root / "demo"
    data_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    diabetes = load_diabetes(as_frame=True)
    df_d = diabetes.frame
    df_d.to_csv(data_dir / "diabetes.csv", index=False)

    inject_missing_values(df_d, target_col="target").to_csv(
        demo_dir / "diabetes_with_nans.csv",
        index=False,
    )

    iris = load_iris(as_frame=True)
    iris.frame.to_csv(data_dir / "iris.csv", index=False)

    print(f"Wrote {data_dir / 'diabetes.csv'}")
    print(f"Wrote {demo_dir / 'diabetes_with_nans.csv'}")
    print(f"Wrote {data_dir / 'iris.csv'}")


if __name__ == "__main__":
    main()
