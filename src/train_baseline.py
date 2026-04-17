#!/usr/bin/env python3
"""Train two baselines and save metrics (subagent / reproducibility demo)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_metrics(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_name: str,
) -> dict:
    """Fit models and return JSON-serializable metrics."""
    numeric_features = list(X_train.select_dtypes(include="number").columns)
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_features)],
        remainder="drop",
    )

    lin = Pipeline(
        steps=[
            ("prep", pre),
            ("model", LinearRegression()),
        ]
    )
    lin.fit(X_train, y_train)
    lin_rmse = float(np.sqrt(np.mean((lin.predict(X_test) - y_test) ** 2)))

    rf = Pipeline(
        steps=[
            ("prep", pre),
            (
                "model",
                GridSearchCV(
                    RandomForestRegressor(random_state=42),
                    param_grid={"n_estimators": [50, 100], "max_depth": [None, 4]},
                    cv=3,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf.fit(X_train, y_train)
    rf_cv = rf.named_steps["model"]
    rf_rmse = float(np.sqrt(np.mean((rf.predict(X_test) - y_test) ** 2)))
    best_params = {k: _json_friendly(v) for k, v in rf_cv.best_params_.items()}

    return {
        "target": target_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "linear_regression_rmse": lin_rmse,
        "random_forest_rmse": rf_rmse,
        "random_forest_best_params": best_params,
    }


def _json_friendly(value: object) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.target not in df.columns:
        raise SystemExit(f"Missing target column {args.target!r}")

    y = df[args.target]
    X = df.drop(columns=[args.target])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed
    )

    metrics = build_metrics(X_train, X_test, y_train, y_test, args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
