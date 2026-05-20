from __future__ import annotations

import pandas as pd

from src.eda import (
    categorical_feature_summary,
    date_feature_summary,
    missing_pattern_summary,
    numeric_feature_summary,
    target_distribution,
    train_test_diff_summary,
)
from tests.conftest import make_test_frame, make_train_frame


def test_target_distribution_returns_count_and_rate() -> None:
    distribution = target_distribution(make_train_frame())
    counts = distribution["count"].astype(int).to_dict()
    rates = distribution["rate"].astype(float).to_dict()

    assert counts[0] == 2
    assert rates[1] == 0.5


def test_missing_pattern_summary_includes_anonymous_patterns() -> None:
    summary = missing_pattern_summary(make_train_frame())

    assert summary["global_missing_rate"] > 0
    assert "loanAmnt" in summary["column_missing_rate"].index
    assert not summary["anonymous_missing_pattern"].empty


def test_numeric_and_categorical_summaries_are_dataframe_outputs() -> None:
    train = make_train_frame()

    numeric = numeric_feature_summary(train)
    categorical = categorical_feature_summary(train.assign(category=["a", "b", "a", "c"]))

    assert "loanAmnt" in numeric.index
    assert "category" in categorical.index


def test_date_summary_parses_issue_and_earliest_credit_dates() -> None:
    summary = date_feature_summary(make_train_frame())

    assert summary["issueDate"]["min"] == "2018-01-01"
    assert summary["earliesCreditLine"]["invalid_count"] == 0


def test_train_test_diff_summary_compares_common_columns() -> None:
    diff = train_test_diff_summary(make_train_frame(), make_test_frame())

    assert "loanAmnt" in diff.index
    assert set(pd.Series(diff["type"]).unique()) <= {"numeric", "categorical"}
