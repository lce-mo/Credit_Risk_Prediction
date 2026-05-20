from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TypedDict

import numpy as np
import pandas as pd

from src.config import DATE_COL, EARLIEST_CREDIT_COL, ID_COL, TARGET_COL
from src.data_io import RawDataBundle


class FeatureBundle(TypedDict):
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    feature_names: list[str]


DEFAULT_FEATURE_GROUPS = ["baseline"]


def build_features(
    raw_data: RawDataBundle,
    feature_groups: Iterable[str] | None = None,
) -> FeatureBundle:
    train = raw_data["train"].copy()
    test = raw_data["test"].copy()
    if TARGET_COL not in train.columns:
        raise ValueError(f"Training data must contain {TARGET_COL!r}")
    if TARGET_COL in test.columns:
        raise ValueError(f"Test data must not contain target column {TARGET_COL!r}")
    y_train = train[TARGET_COL].astype(int).reset_index(drop=True)

    enabled_groups = set(DEFAULT_FEATURE_GROUPS)
    if feature_groups is not None:
        enabled_groups.update(feature_groups)

    combined = pd.concat(
        [
            train.drop(columns=[TARGET_COL]).assign(__dataset="train"),
            test.assign(__dataset="test"),
        ],
        ignore_index=True,
        sort=False,
    )
    if ID_COL not in combined.columns:
        raise ValueError(f"Input data must contain id column {ID_COL!r}")

    feature_frame = combined.drop(columns=[ID_COL, "__dataset"])
    feature_frame["row_missing_count"] = feature_frame.isna().sum(axis=1).astype(float)

    _add_baseline_date_features(feature_frame)
    if "date_features" in enabled_groups:
        _add_extended_date_features(feature_frame)
    if "employment_features" in enabled_groups:
        _add_employment_features(feature_frame)
    if "grade_features" in enabled_groups:
        _add_grade_features(feature_frame)
    if "frequency_features" in enabled_groups:
        _add_frequency_features(feature_frame)
    if "missing_indicator_features" in enabled_groups:
        _add_missing_indicator_features(feature_frame)
    if "credit_range_features" in enabled_groups:
        _add_credit_range_features(feature_frame)
    if "anonymous_stat_features" in enabled_groups:
        _add_anonymous_stat_features(feature_frame)

    encoded = _encode_and_fill(feature_frame)
    n_train = len(train)
    X_train = encoded.iloc[:n_train].reset_index(drop=True)
    X_test = encoded.iloc[n_train:].reset_index(drop=True)
    X_train.columns = X_train.columns.astype(str)
    X_test.columns = X_test.columns.astype(str)
    feature_names = X_train.columns.tolist()
    if feature_names != X_test.columns.tolist():
        raise ValueError("Train and test feature columns are not aligned")
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "feature_names": feature_names,
    }


def _add_baseline_date_features(frame: pd.DataFrame) -> None:
    if DATE_COL in frame.columns:
        issue_date = pd.to_datetime(frame[DATE_COL], errors="coerce")
        reference = issue_date.min()
        frame[f"{DATE_COL}_year"] = issue_date.dt.year
        frame[f"{DATE_COL}_month"] = issue_date.dt.month
        frame[f"{DATE_COL}_days_from_min"] = (issue_date - reference).dt.days
    if EARLIEST_CREDIT_COL in frame.columns:
        earliest = pd.to_datetime(frame[EARLIEST_CREDIT_COL], format="%b-%Y", errors="coerce")
        frame[f"{EARLIEST_CREDIT_COL}_year"] = earliest.dt.year
        frame[f"{EARLIEST_CREDIT_COL}_month"] = earliest.dt.month


def _add_extended_date_features(frame: pd.DataFrame) -> None:
    if DATE_COL in frame.columns:
        issue_date = pd.to_datetime(frame[DATE_COL], errors="coerce")
        frame[f"{DATE_COL}_quarter"] = issue_date.dt.quarter
    if DATE_COL in frame.columns and EARLIEST_CREDIT_COL in frame.columns:
        issue_date = pd.to_datetime(frame[DATE_COL], errors="coerce")
        earliest = pd.to_datetime(frame[EARLIEST_CREDIT_COL], format="%b-%Y", errors="coerce")
        frame["credit_history_months"] = (
            (issue_date.dt.year - earliest.dt.year) * 12 + issue_date.dt.month - earliest.dt.month
        )


def _add_employment_features(frame: pd.DataFrame) -> None:
    if "employmentLength" in frame.columns:
        frame["employmentLength_years"] = frame["employmentLength"].map(_parse_employment_length)


def _parse_employment_length(value: object) -> float:
    if _is_missing_scalar(value):
        return np.nan
    text = str(value).strip()
    if text.startswith("<"):
        return 0.5
    if text.startswith("10+"):
        return 10.0
    match = re.search(r"\d+", text)
    return float(match.group(0)) if match else np.nan


def _add_grade_features(frame: pd.DataFrame) -> None:
    if "grade" in frame.columns:
        grade_map = {grade: index for index, grade in enumerate(list("ABCDEFG"), start=1)}
        frame["grade_order"] = frame["grade"].map(grade_map)
    if "subGrade" in frame.columns:
        frame["subGrade_order"] = frame["subGrade"].map(_subgrade_to_order)


def _subgrade_to_order(value: object) -> float:
    if _is_missing_scalar(value):
        return np.nan
    text = str(value).strip()
    if len(text) < 2:
        return np.nan
    grade_base = {grade: index for index, grade in enumerate(list("ABCDEFG"), start=0)}
    number_match = re.search(r"\d+", text)
    if text[0] not in grade_base or number_match is None:
        return np.nan
    return float(grade_base[text[0]] * 5 + int(number_match.group(0)))


def _add_frequency_features(frame: pd.DataFrame) -> None:
    candidate_columns = [
        column
        for column in frame.columns
        if frame[column].dtype == "object" or column in {"employmentTitle", "postCode", "title"}
    ]
    for column in candidate_columns:
        counts = frame[column].value_counts(dropna=False)
        frame[f"{column}_freq"] = frame[column].map(counts).astype(float) / len(frame)


def _add_missing_indicator_features(frame: pd.DataFrame) -> None:
    for column in list(frame.columns):
        if frame[column].isna().any():
            frame[f"{column}_was_missing"] = frame[column].isna().astype(float)


def _add_credit_range_features(frame: pd.DataFrame) -> None:
    if {"ficoRangeLow", "ficoRangeHigh"} <= set(frame.columns):
        frame["fico_mean"] = (frame["ficoRangeLow"] + frame["ficoRangeHigh"]) / 2
        frame["fico_width"] = frame["ficoRangeHigh"] - frame["ficoRangeLow"]
    if {"dti", "annualIncome"} <= set(frame.columns):
        frame["dti_income_interaction"] = frame["dti"] * np.log1p(frame["annualIncome"])
    if {"delinquency_2years", "pubRec", "pubRecBankruptcies"} <= set(frame.columns):
        frame["credit_event_count"] = (
            frame["delinquency_2years"].fillna(0)
            + frame["pubRec"].fillna(0)
            + frame["pubRecBankruptcies"].fillna(0)
        )


def _add_anonymous_stat_features(frame: pd.DataFrame) -> None:
    anon_columns = [column for column in frame.columns if re.fullmatch(r"n\d+", str(column))]
    if not anon_columns:
        return
    anon = frame[anon_columns].apply(pd.to_numeric, errors="coerce")
    frame["anonymous_missing_count"] = anon.isna().sum(axis=1).astype(float)
    frame["anonymous_mean"] = anon.mean(axis=1)
    frame["anonymous_std"] = anon.std(axis=1)
    frame["anonymous_max"] = anon.max(axis=1)
    frame["anonymous_min"] = anon.min(axis=1)


def _encode_and_fill(frame: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            date_series = pd.Series(pd.to_datetime(series, errors="coerce"), index=frame.index)
            numeric = date_series.astype("int64").astype(float)
            numeric[numeric < 0] = np.nan
            encoded[column] = numeric
        elif pd.api.types.is_numeric_dtype(series):
            encoded[column] = pd.to_numeric(series, errors="coerce")
        else:
            codes, _ = pd.factorize(series.astype("string"), sort=True, use_na_sentinel=True)
            encoded[column] = codes.astype(float)

    encoded = encoded.replace([np.inf, -np.inf], np.nan)
    medians = encoded.median(numeric_only=True).fillna(0.0)
    encoded = encoded.fillna(medians).fillna(0.0).astype(float)
    return encoded


def _is_missing_scalar(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float):
        return bool(np.isnan(value))
    return False
