from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import EXPERIMENT_NOTES_DIR, ID_COL, TARGET_COL, ensure_directories
from src.data_io import RawDataBundle, load_raw_data


def check_id_unique(train: pd.DataFrame, test: pd.DataFrame) -> None:
    for name, frame in [("train", train), ("test", test)]:
        if ID_COL not in frame.columns:
            raise ValueError(f"{name} data is missing id column {ID_COL!r}")
        duplicated = int(frame[ID_COL].duplicated().sum())
        if duplicated:
            raise ValueError(f"{name} data contains {duplicated} duplicated id values")


def check_feature_columns(train: pd.DataFrame, test: pd.DataFrame) -> None:
    train_features = set(train.columns) - {TARGET_COL}
    test_features = set(test.columns)
    missing_in_test = sorted(train_features - test_features)
    extra_in_test = sorted(test_features - train_features)
    if missing_in_test or extra_in_test:
        raise ValueError(
            "Train/test feature columns differ; "
            f"missing_in_test={missing_in_test}, extra_in_test={extra_in_test}"
        )


def check_target_values(train: pd.DataFrame) -> None:
    if TARGET_COL not in train.columns:
        raise ValueError(f"Training data is missing target column {TARGET_COL!r}")
    missing_count = int(train[TARGET_COL].isna().sum())
    if missing_count:
        raise ValueError(f"Target column contains {missing_count} missing values")
    values = set(train[TARGET_COL].unique().tolist())
    if not values <= {0, 1}:
        raise ValueError(f"Target column contains illegal values: {sorted(values, key=str)}")


def check_sample_submit(test: pd.DataFrame, sample_submit: pd.DataFrame) -> None:
    if list(sample_submit.columns) != [ID_COL, TARGET_COL]:
        raise ValueError(f"Sample submit columns must be {[ID_COL, TARGET_COL]}")
    if len(sample_submit) != len(test):
        raise ValueError(
            f"Sample submit rows ({len(sample_submit)}) must equal test rows ({len(test)})"
        )
    if not sample_submit[ID_COL].reset_index(drop=True).equals(test[ID_COL].reset_index(drop=True)):
        raise ValueError("Sample submit id order must match test id order")


def build_missing_summary(
    train: pd.DataFrame, test: pd.DataFrame
) -> dict[str, list[dict[str, Any]]]:
    return {
        "train": _missing_records(train),
        "test": _missing_records(test),
    }


def _missing_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing_count = frame.isna().sum()
    return (
        pd.DataFrame(
            {
                "column": missing_count.index,
                "missing_count": missing_count.astype(int).values,
                "missing_rate": (missing_count / len(frame)).astype(float).values,
            }
        )
        .sort_values(["missing_rate", "missing_count"], ascending=False)
        .reset_index(drop=True)
    )


def _missing_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in _missing_frame(frame).to_dict(orient="records"):
        records.append(
            {
                "column": str(row["column"]),
                "missing_count": int(row["missing_count"]),
                "missing_rate": float(row["missing_rate"]),
            }
        )
    return records


def build_basic_summary(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    numeric_columns = train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = train.select_dtypes(exclude=["number"]).columns.tolist()
    target_counts = train[TARGET_COL].value_counts(dropna=False).to_dict()
    numeric_ranges = {
        column: {
            "min": _safe_float(train[column].min()),
            "max": _safe_float(train[column].max()),
        }
        for column in numeric_columns
        if column != TARGET_COL
    }
    categorical_cardinality = {
        column: int(train[column].nunique(dropna=True)) for column in categorical_columns
    }
    return {
        "train_rows": int(len(train)),
        "train_columns": int(len(train.columns)),
        "test_rows": int(len(test)),
        "test_columns": int(len(test.columns)),
        "target_counts": {str(key): int(value) for key, value in target_counts.items()},
        "target_rate": _safe_float(train[TARGET_COL].mean()),
        "numeric_ranges": numeric_ranges,
        "categorical_cardinality": categorical_cardinality,
    }


def run_data_checks(raw_data: RawDataBundle) -> dict[str, Any]:
    train = raw_data["train"]
    test = raw_data["test"]
    sample_submit = raw_data["sample_submit"]
    check_id_unique(train, test)
    check_feature_columns(train, test)
    check_target_values(train)
    check_sample_submit(test, sample_submit)
    return {
        "checks": {
            "id_unique": "passed",
            "feature_columns": "passed",
            "target_values": "passed",
            "sample_submit": "passed",
        },
        "basic": build_basic_summary(train, test),
        "missing": build_missing_summary(train, test),
    }


def write_data_check_summary(summary: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    basic = summary["basic"]
    lines = [
        "# 数据检查摘要",
        "",
        "## 检查项",
        "",
        "| 检查 | 状态 |",
        "| --- | --- |",
    ]
    for check_name, status in summary.get("checks", {}).items():
        lines.append(f"| {check_name} | {status} |")
    lines.extend(
        [
            "",
            "## 基础信息",
            "",
            "| 指标 | 值 |",
            "| --- | --- |",
        ]
    )
    for key in ["train_rows", "train_columns", "test_rows", "test_columns", "target_rate"]:
        lines.append(f"| {key} | {basic[key]} |")
    lines.extend(
        [
            "",
            "## 标签分布",
            "",
            "| 标签 | 数量 |",
            "| --- | --- |",
        ]
    )
    for label, count in basic["target_counts"].items():
        lines.append(f"| {label} | {count} |")
    lines.extend(
        [
            "",
            "## 缺失率最高字段",
            "",
            "| 数据集 | 字段 | 缺失数 | 缺失率 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for dataset_name, rows in summary["missing"].items():
        for row in rows[:20]:
            lines.append(
                f"| {dataset_name} | {row['column']} | {row['missing_count']} | "
                f"{row['missing_rate']:.6f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _safe_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def main() -> None:
    ensure_directories()
    summary = run_data_checks(load_raw_data())
    path = write_data_check_summary(summary, EXPERIMENT_NOTES_DIR / "data_check_summary.md")
    print(f"Data check summary written to {path.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
