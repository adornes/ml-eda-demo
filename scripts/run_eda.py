#!/usr/bin/env python3
"""Deterministic EDA: report + figures for a CSV (pandas + seaborn)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def write_report(
    df: pd.DataFrame,
    target: str,
    report_path: Path,
    figure_dir: Path,
) -> None:
    """Write markdown summary and save standard figures."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    lines: list[str] = [
        "# EDA report",
        "",
        f"- **Rows:** {len(df)}",
        f"- **Columns:** {len(df.columns)}",
        "",
        "## Schema",
        "",
        df.dtypes.astype(str).to_markdown(),
        "",
        "## Missing values",
        "",
        df.isna().sum().sort_values(ascending=False).to_markdown(),
        "",
    ]

    numeric_df = df.select_dtypes(include="number")
    if target not in numeric_df.columns:
        raise ValueError(f"Target {target!r} must be numeric for this demo script.")

    corr = numeric_df.corr(numeric_only=True)
    lines.extend(["## Correlation with target", "", corr[target].sort_values(ascending=False).to_markdown(), ""])

    heatmap_path = figure_dir / "correlation_heatmap.png"
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0)
    plt.title("Correlation heatmap (numeric columns)")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=120)
    plt.close()
    lines.extend([f"![correlation heatmap](figures/{heatmap_path.name})", ""])

    target_plot = figure_dir / "target_distribution.png"
    plt.figure(figsize=(8, 4))
    sns.histplot(df[target], kde=True)
    plt.title(f"Distribution of {target}")
    plt.tight_layout()
    plt.savefig(target_plot, dpi=120)
    plt.close()
    lines.extend([f"![target distribution](figures/{target_plot.name})", ""])

    ranked = corr[target].drop(labels=[target], errors="ignore").abs().sort_values(ascending=False)
    top_features = list(ranked.head(3).index)
    for i, col in enumerate(top_features, start=1):
        out_path = figure_dir / f"top_feature_scatter_{i}.png"
        plt.figure(figsize=(6, 4))
        sns.scatterplot(data=df, x=col, y=target, alpha=0.6)
        plt.title(f"{target} vs {col}")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
        plt.close()
        lines.extend([f"![scatter {col}](figures/{out_path.name})", ""])

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/eda_report.md"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("results/figures"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    write_report(df, args.target, args.report, args.figure_dir)
    print(f"Wrote {args.report}")
    print(f"Figures in {args.figure_dir}")


if __name__ == "__main__":
    main()
