from __future__ import annotations

from pathlib import Path

import pytest

from src.data_check import (
    build_basic_summary,
    build_missing_summary,
    check_feature_columns,
    check_id_unique,
    check_sample_submit,
    check_target_values,
    run_data_checks,
    write_data_check_summary,
)
from tests.conftest import make_raw_data, make_sample_submit, make_test_frame, make_train_frame


def test_run_data_checks_returns_basic_and_missing_summaries() -> None:
    summary = run_data_checks(make_raw_data())

    assert summary["basic"]["train_rows"] == 4
    assert summary["checks"]["feature_columns"] == "passed"
    assert summary["basic"]["target_counts"] == {"0": 2, "1": 2}
    assert summary["missing"]["train"][0]["column"] in make_train_frame().columns


def test_check_id_unique_rejects_duplicate_ids() -> None:
    train = make_train_frame()
    train.loc[1, "id"] = train.loc[0, "id"]

    with pytest.raises(ValueError, match="duplicated id"):
        check_id_unique(train, make_test_frame())


def test_check_feature_columns_reports_train_test_difference() -> None:
    test = make_test_frame().drop(columns=["loanAmnt"])

    with pytest.raises(ValueError, match="feature columns differ"):
        check_feature_columns(make_train_frame(), test)


def test_check_target_values_rejects_illegal_and_missing_labels() -> None:
    train = make_train_frame()
    train.loc[0, "isDefault"] = 2
    with pytest.raises(ValueError, match="illegal values"):
        check_target_values(train)

    train = make_train_frame()
    train.loc[0, "isDefault"] = None
    with pytest.raises(ValueError, match="missing"):
        check_target_values(train)


def test_check_sample_submit_requires_test_id_order() -> None:
    test = make_test_frame()
    sample_submit = make_sample_submit(test).iloc[::-1].reset_index(drop=True)

    with pytest.raises(ValueError, match="id order"):
        check_sample_submit(test, sample_submit)


def test_summary_builders_and_writer_create_markdown(tmp_path: Path) -> None:
    train = make_train_frame()
    test = make_test_frame()
    summary = {
        "basic": build_basic_summary(train, test),
        "missing": build_missing_summary(train, test),
    }

    output_path = write_data_check_summary(summary, tmp_path / "summary.md")

    assert output_path.read_text(encoding="utf-8").startswith("# 数据检查摘要")
    assert "## 检查项" in output_path.read_text(encoding="utf-8")
    assert "| train_rows | 4 |" in output_path.read_text(encoding="utf-8")
