#!/usr/bin/env python3
"""Model diagnostics and interpretability artifacts (plots + markdown report)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")


def _numeric_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Build the same numeric scaler block as ``train_baseline.build_metrics``."""
    numeric_features = list(X_train.select_dtypes(include="number").columns)
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_features)],
        remainder="drop",
    )


def _build_linear_pipeline(pre: ColumnTransformer) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", pre),
            ("model", LinearRegression()),
        ]
    )


def _build_rf_pipeline(pre: ColumnTransformer, rf_params: dict[str, Any]) -> Pipeline:
    model = RandomForestRegressor(random_state=42, **rf_params)
    return Pipeline(
        steps=[
            ("prep", pre),
            ("model", model),
        ]
    )


def _rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _load_rf_params(metrics_path: Path) -> dict[str, Any]:
    """Load RandomForest hyperparameters saved by ``train_baseline``."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    params = payload.get("random_forest_best_params")
    if not isinstance(params, dict):
        raise SystemExit(
            f"Missing or invalid 'random_forest_best_params' in {metrics_path}"
        )
    out: dict[str, Any] = {}
    for key, value in params.items():
        if key == "max_depth":
            if value is None or value == "None":
                out[key] = None
            else:
                out[key] = int(value)
        elif key == "n_estimators":
            out[key] = int(value)
        else:
            out[key] = value
    return out


def _plot_residuals_dual(
    y_test: pd.Series | np.ndarray,
    lin_pred: np.ndarray,
    rf_pred: np.ndarray,
    out_path: Path,
) -> None:
    """Residuals vs predicted for linear regression and random forest."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    titles = ("Linear regression", "Random forest")
    preds = (lin_pred, rf_pred)
    for ax, title, pred in zip(axes, titles, preds, strict=True):
        residuals = np.asarray(y_test) - pred
        sns.scatterplot(x=pred, y=residuals, ax=ax, alpha=0.75, edgecolor="none")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (actual − predicted)")
    fig.suptitle("Residuals vs predicted (test set)", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_predicted_vs_actual(
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    model_label: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    y_t = np.asarray(y_test)
    sns.scatterplot(x=y_t, y=y_pred, ax=ax, alpha=0.75, edgecolor="none")
    lims = [min(y_t.min(), y_pred.min()), max(y_t.max(), y_pred.max())]
    ax.plot(lims, lims, color="black", linewidth=0.8, linestyle="--", label="Ideal")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Predicted vs actual — {model_label}")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_permutation_importance(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_names: list[str],
    out_path: Path,
    n_repeats: int = 15,
) -> tuple[pd.DataFrame, list[tuple[str, float]]]:
    """Bar chart of mean permutation importance; return table and top-3 list."""
    result = permutation_importance(
        pipeline,
        X_train,
        y_train,
        n_repeats=n_repeats,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    means = result.importances_mean
    stds = result.importances_std
    table = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": means,
            "importance_std": stds,
        }
    ).sort_values("importance_mean", ascending=False)

    top = table.head(3)
    top_list: list[tuple[str, float]] = list(
        zip(top["feature"], top["importance_mean"], strict=True)
    )

    plot_df = table.head(min(15, len(table)))
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.35 * len(plot_df))))
    sns.barplot(
        data=plot_df,
        y="feature",
        x="importance_mean",
        xerr=plot_df["importance_std"],
        ax=ax,
        orient="h",
        color="steelblue",
    )
    ax.set_xlabel("Mean Δ RMSE when feature permuted (higher = more important)")
    ax.set_title("Permutation importance (train set)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return table, top_list


def _plot_learning_curve(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    out_path: Path,
) -> tuple[float, float, str]:
    """Plot learning curve; return final train RMSE, val RMSE, and a short note."""
    train_sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X_train,
        y_train,
        train_sizes=np.linspace(0.15, 1.0, 6),
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )
    train_rmse = -train_scores
    val_rmse = -val_scores
    train_mean = train_rmse.mean(axis=1)
    val_mean = val_rmse.mean(axis=1)
    train_std = train_rmse.std(axis=1)
    val_std = val_rmse.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_sizes, train_mean, marker="o", label="Train RMSE (mean CV)")
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
    )
    ax.plot(train_sizes, val_mean, marker="o", label="Validation RMSE (mean CV)")
    ax.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15,
    )
    ax.set_xlabel("Training set size")
    ax.set_ylabel("RMSE")
    ax.set_title("Learning curve (5-fold CV)")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    final_gap = float(train_mean[-1] - val_mean[-1])
    if final_gap > 0.15 * max(val_mean[-1], 1e-6):
        note = (
            "Train error sits meaningfully below validation error at the largest "
            "training size — possible overfitting or high variance."
        )
    elif val_mean[-1] > val_mean[0] * 0.98 and len(val_mean) > 1:
        note = (
            "Validation error changes only modestly with more training data — "
            "extra samples may yield limited gains."
        )
    else:
        note = (
            "Validation error improves as training size grows — more data may help "
            "if available."
        )

    return float(train_mean[-1]), float(val_mean[-1]), note


def _residual_pattern_note(
    y_test: pd.Series | np.ndarray, lin_pred: np.ndarray, rf_pred: np.ndarray
) -> tuple[str, str]:
    """Short notes on residual curvature (correlation pred vs residual)."""
    y_t = np.asarray(y_test)
    notes = []
    for name, pred in (("Linear regression", lin_pred), ("Random forest", rf_pred)):
        res = y_t - pred
        if np.std(pred) < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(pred, res)[0, 1])
        if abs(corr) < 0.15:
            notes.append(f"{name}: weak pred–residual correlation ({corr:.2f}).")
        else:
            notes.append(
                f"{name}: pred–residual correlation {corr:.2f} — pattern may indicate "
                "non-linearity or heteroscedasticity."
            )
    return notes[0], notes[1]


def write_diagnostics_report(
    out_path: Path,
    winner_name: str,
    lin_rmse: float,
    rf_rmse: float,
    top_features: list[tuple[str, float]],
    lin_residual_note: str,
    rf_residual_note: str,
    learning_note: str,
    final_train_rmse: float,
    final_val_rmse: float,
) -> None:
    """Write markdown narrative referencing generated figures."""
    rel = "figures"
    top_lines = "\n".join(
        f"{i + 1}. **{name}** — mean importance {val:.4f}"
        for i, (name, val) in enumerate(top_features)
    )
    body = f"""# Model diagnostics report

## Summary

- **Winner on hold-out RMSE:** {winner_name}
- **Linear regression RMSE:** {lin_rmse:.4f}
- **Random forest RMSE:** {rf_rmse:.4f}

## Figures

- Residuals vs predicted (both models): [`{rel}/residuals.png`]({rel}/residuals.png)
- Predicted vs actual (winner): [`{rel}/predicted_vs_actual.png`]({rel}/predicted_vs_actual.png)
- Permutation importance (winner, train set): [`{rel}/feature_importance.png`]({rel}/feature_importance.png)
- Learning curve (winner, 5-fold CV): [`{rel}/learning_curve.png`]({rel}/learning_curve.png)

## Top features (permutation importance)

{top_lines}

## Residual patterns (test set)

- {lin_residual_note}
- {rf_residual_note}

## Learning curve (winner)

- Final CV train RMSE (largest train size): **{final_train_rmse:.4f}**
- Final CV validation RMSE (largest train size): **{final_val_rmse:.4f}**
- **Interpretation:** {learning_note}
"""
    out_path.write_text(body.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("results/metrics.json"),
        help="Metrics JSON from train_baseline (for RF hyperparameters).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/diagnostics"),
        help="Directory for report and figures/.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.metrics.is_file():
        raise SystemExit(
            f"Metrics file not found: {args.metrics}. Run train_baseline first."
        )

    df = pd.read_csv(args.input)
    if args.target not in df.columns:
        raise SystemExit(f"Missing target column {args.target!r}")

    y = df[args.target]
    X = df.drop(columns=[args.target])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed
    )

    rf_params = _load_rf_params(args.metrics)
    pre_lin = _numeric_preprocessor(X_train)
    pre_rf = _numeric_preprocessor(X_train)
    lin_pipe = _build_linear_pipeline(pre_lin)
    rf_pipe = _build_rf_pipeline(pre_rf, rf_params)

    lin_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lin_pred = lin_pipe.predict(X_test)
    rf_pred = rf_pipe.predict(X_test)
    lin_rmse = _rmse(y_test, lin_pred)
    rf_rmse = _rmse(y_test, rf_pred)

    if lin_rmse <= rf_rmse:
        winner_name = "Linear regression"
        winner_pipe = lin_pipe
        winner_pred = lin_pred
    else:
        winner_name = "Random forest"
        winner_pipe = rf_pipe
        winner_pred = rf_pred

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    _plot_residuals_dual(y_test, lin_pred, rf_pred, fig_dir / "residuals.png")
    _plot_predicted_vs_actual(
        y_test, winner_pred, winner_name, fig_dir / "predicted_vs_actual.png"
    )

    feature_names = list(X_train.columns)
    _, top_list = _plot_permutation_importance(
        winner_pipe,
        X_train,
        y_train,
        feature_names,
        fig_dir / "feature_importance.png",
    )

    final_train_rmse, final_val_rmse, learning_note = _plot_learning_curve(
        winner_pipe, X_train, y_train, fig_dir / "learning_curve.png"
    )

    lin_note, rf_note = _residual_pattern_note(y_test, lin_pred, rf_pred)

    report_path = args.out_dir / "diagnostics_report.md"
    write_diagnostics_report(
        report_path,
        winner_name=winner_name,
        lin_rmse=lin_rmse,
        rf_rmse=rf_rmse,
        top_features=top_list,
        lin_residual_note=lin_note,
        rf_residual_note=rf_note,
        learning_note=learning_note,
        final_train_rmse=final_train_rmse,
        final_val_rmse=final_val_rmse,
    )

    print(f"Wrote {report_path}")
    print(f"Wrote figures under {fig_dir}")


if __name__ == "__main__":
    main()
