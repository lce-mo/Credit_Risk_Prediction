from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_io import load_raw_data, read_csv_checked


def test_read_csv_checked_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_csv_checked(tmp_path / "missing.csv")


def test_read_csv_checked_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        read_csv_checked(path)


def test_load_raw_data_validates_contract(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    sample_path = tmp_path / "sample.csv"
    pd.DataFrame({"id": [1], "feature": [10], "isDefault": [0]}).to_csv(train_path, index=False)
    pd.DataFrame({"id": [2], "feature": [20]}).to_csv(test_path, index=False)
    pd.DataFrame({"id": [2], "isDefault": [0.5]}).to_csv(sample_path, index=False)

    raw_data = load_raw_data(train_path, test_path, sample_path)

    assert list(raw_data) == ["train", "test", "sample_submit"]
    assert raw_data["train"].shape == (1, 3)


def test_load_raw_data_rejects_bad_sample_columns(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    sample_path = tmp_path / "sample.csv"
    pd.DataFrame({"id": [1], "feature": [10], "isDefault": [0]}).to_csv(train_path, index=False)
    pd.DataFrame({"id": [2], "feature": [20]}).to_csv(test_path, index=False)
    pd.DataFrame({"isDefault": [0.5], "id": [2]}).to_csv(sample_path, index=False)

    with pytest.raises(ValueError, match="Sample submit columns"):
        load_raw_data(train_path, test_path, sample_path)
