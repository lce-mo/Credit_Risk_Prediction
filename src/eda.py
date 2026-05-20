from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import DATE_COL, EARLIEST_CREDIT_COL, TARGET_COL


def target_distribution(train: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COL not in train.columns:
        raise ValueError(f"Training data must contain target column {TARGET_COL!r}")
    counts = train[TARGET_COL].value_counts(dropna=False).sort_index()
    total = len(train)
    return pd.DataFrame({"count": counts, "rate": counts / total})


def missing_pattern_summary(df: pd.DataFrame) -> dict[str, Any]:
    missing_rate = df.isna().mean().sort_values(ascending=False)
    anonymous_columns = [column for column in df.columns if str(column).startswith("n")]
    anonymous_missing_pattern = (
        df[anonymous_columns]
        .isna()
        .astype(int)
        .astype(str)
        .agg("".join, axis=1)
        .value_counts()
        .head(20)
        if anonymous_columns
        else pd.Series(dtype=int)
    )
    return {
        "global_missing_rate": float(df.isna().sum().sum() / (df.shape[0] * df.shape[1])),
        "column_missing_rate": missing_rate,
        "anonymous_missing_pattern": anonymous_missing_pattern,
    }


def numeric_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=["number"])
    if numeric.empty:
        return pd.DataFrame()
    summary = numeric.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    summary["missing_rate"] = numeric.isna().mean()
    summary["skew"] = numeric.skew(numeric_only=True)
    return summary


def categorical_feature_summary(df: pd.DataFrame, rare_threshold: float = 0.01) -> pd.DataFrame:
    categorical = df.select_dtypes(exclude=["number"])
    rows: list[dict[str, Any]] = []
    for column in categorical.columns:
        value_counts = categorical[column].value_counts(dropna=False)
        rare_rate = float(value_counts[value_counts / len(df) < rare_threshold].sum() / len(df))
        rows.append(
            {
                "column": column,
                "n_unique": int(categorical[column].nunique(dropna=True)),
                "top_value": str(value_counts.index[0]) if not value_counts.empty else "",
                "top_count": int(value_counts.iloc[0]) if not value_counts.empty else 0,
                "rare_rate": rare_rate,
            }
        )
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()


def date_feature_summary(df: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if DATE_COL in df.columns:
        issue_date = pd.to_datetime(df[DATE_COL], errors="coerce")
        result[DATE_COL] = {
            "min": str(issue_date.min().date()) if not issue_date.isna().all() else "",
            "max": str(issue_date.max().date()) if not issue_date.isna().all() else "",
            "monthly_counts": issue_date.dt.to_period("M").value_counts().sort_index(),
            "invalid_count": int(issue_date.isna().sum()),
        }
    if EARLIEST_CREDIT_COL in df.columns:
        earliest = pd.to_datetime(df[EARLIEST_CREDIT_COL], format="%b-%Y", errors="coerce")
        result[EARLIEST_CREDIT_COL] = {
            "min": str(earliest.min().date()) if not earliest.isna().all() else "",
            "max": str(earliest.max().date()) if not earliest.isna().all() else "",
            "invalid_count": int(earliest.isna().sum()),
        }
    return result


def train_test_diff_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    train_features = train.drop(columns=[TARGET_COL], errors="ignore")
    common_columns = [column for column in train_features.columns if column in test.columns]
    rows: list[dict[str, Any]] = []
    for column in common_columns:
        if pd.api.types.is_numeric_dtype(train_features[column]):
            train_mean = float(pd.to_numeric(train_features[column], errors="coerce").mean())
            test_mean = float(pd.to_numeric(test[column], errors="coerce").mean())
            diff = abs(train_mean - test_mean)
            rows.append(
                {
                    "column": column,
                    "type": "numeric",
                    "train_metric": train_mean,
                    "test_metric": test_mean,
                    "abs_diff": diff,
                }
            )
        else:
            train_unique = int(train_features[column].nunique(dropna=True))
            test_unique = int(test[column].nunique(dropna=True))
            rows.append(
                {
                    "column": column,
                    "type": "categorical",
                    "train_metric": train_unique,
                    "test_metric": test_unique,
                    "abs_diff": abs(train_unique - test_unique),
                }
            )
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()
