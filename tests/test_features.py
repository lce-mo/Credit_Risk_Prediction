from __future__ import annotations

import numpy as np
import pytest

from src.features import build_features
from tests.conftest import make_raw_data


def test_build_features_returns_aligned_numeric_matrices_without_leakage_columns() -> None:
    feature_bundle = build_features(make_raw_data())

    assert feature_bundle["X_train"].shape[0] == 4
    assert feature_bundle["X_test"].shape[0] == 4
    assert feature_bundle["feature_names"] == feature_bundle["X_train"].columns.tolist()
    assert feature_bundle["feature_names"] == feature_bundle["X_test"].columns.tolist()
    assert "id" not in feature_bundle["feature_names"]
    assert "isDefault" not in feature_bundle["feature_names"]
    assert np.isfinite(feature_bundle["X_train"].to_numpy()).all()


@pytest.mark.parametrize(
    ("feature_group", "expected_column"),
    [
        ("date_features", "credit_history_months"),
        ("employment_features", "employmentLength_years"),
        ("grade_features", "grade_order"),
        ("frequency_features", "grade_freq"),
        ("missing_indicator_features", "loanAmnt_was_missing"),
        ("credit_range_features", "fico_mean"),
        ("anonymous_stat_features", "anonymous_mean"),
    ],
)
def test_feature_groups_can_be_enabled_individually(
    feature_group: str, expected_column: str
) -> None:
    feature_bundle = build_features(make_raw_data(), feature_groups=[feature_group])

    assert expected_column in feature_bundle["feature_names"]
    assert feature_bundle["X_train"].columns.tolist() == feature_bundle["X_test"].columns.tolist()


def test_build_features_requires_target_column() -> None:
    raw_data = make_raw_data()
    raw_data["train"] = raw_data["train"].drop(columns=["isDefault"])

    with pytest.raises(ValueError, match="isDefault"):
        build_features(raw_data)


def test_build_features_rejects_target_column_in_test_data() -> None:
    raw_data = make_raw_data()
    raw_data["test"] = raw_data["test"].assign(isDefault=[0, 1, 0, 1])

    with pytest.raises(ValueError, match="must not contain target"):
        build_features(raw_data)
