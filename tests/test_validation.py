from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import (
    calc_auc,
    make_stratified_folds,
    make_time_split,
    validate_folds,
    validate_time_split,
)


def test_make_stratified_folds_covers_each_sample_once() -> None:
    y = pd.Series([0, 1] * 10)
    folds = make_stratified_folds(y, n_splits=5, random_seed=2026)

    validate_folds(folds, y, tolerance=0.01)
    assert len(folds) == 5
    assert [fold.fold_id for fold in folds] == [1, 2, 3, 4, 5]


def test_make_time_split_uses_later_rows_for_validation() -> None:
    issue_dates = pd.Series(pd.date_range("2020-01-01", periods=10, freq="MS"))

    train_idx, valid_idx = make_time_split(issue_dates, valid_ratio=0.3)

    assert train_idx.tolist() == list(range(7))
    assert valid_idx.tolist() == [7, 8, 9]
    validate_time_split(issue_dates, train_idx, valid_idx)


def test_make_time_split_rejects_bad_ratio_and_dates() -> None:
    with pytest.raises(ValueError, match="valid_ratio"):
        make_time_split(pd.Series(["2020-01-01"]), valid_ratio=1.0)

    with pytest.raises(ValueError, match="at least two rows"):
        make_time_split(pd.Series([], dtype=str))

    with pytest.raises(ValueError, match="at least two rows"):
        make_time_split(pd.Series(["2020-01-01"]))

    with pytest.raises(ValueError, match="unparsable"):
        make_time_split(pd.Series(["not-a-date", "2020-01-01"]))


def test_calc_auc_requires_two_classes() -> None:
    assert calc_auc([0, 1], [0.2, 0.8]) == 1.0

    with pytest.raises(ValueError, match="two target classes"):
        calc_auc(np.array([1, 1]), np.array([0.4, 0.5]))
