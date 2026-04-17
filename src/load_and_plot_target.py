#!/usr/bin/env python3
"""Load diabetes.csv and plot the target variable distribution."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str,
    output_path: Path,
) -> None:
    """Plot a histogram with KDE for the target column and save to disk.

    Args:
        df: Loaded dataframe.
        target_column: Name of the target column.
        output_path: Path for the PNG figure.

    Raises:
        ValueError: If the target column is missing from the dataframe.
    """
    if target_column not in df.columns:
        raise ValueError(f"Column {target_column!r} not found. Columns: {list(df.columns)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 4))
    sns.histplot(df[target_column], kde=True)
    plt.title(f"Distribution of {target_column}")
    plt.xlabel(target_column)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/diabetes.csv"),
        help="Path to the CSV file.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="target",
        help="Name of the target column.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/figures/target_distribution.png"),
        help="Where to save the figure.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    plot_target_distribution(df, args.target, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
