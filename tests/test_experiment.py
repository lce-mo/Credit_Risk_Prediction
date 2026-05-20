from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.experiment import (
    EXPERIMENT_FIELDS,
    append_experiment_record,
    create_experiment_id,
    validate_experiment_record,
    write_experiment_note,
)


def make_record(submission_path: str = "outputs/submissions/submission.csv") -> dict[str, str]:
    return {
        "experiment_id": "baseline_001",
        "created_at": "2026-05-19T10:00:00",
        "stage": "baseline",
        "feature_set": "baseline",
        "model": "lightgbm",
        "params": "{}",
        "validation": "stratified_5_fold",
        "cv_auc_mean": "0.750000",
        "cv_auc_std": "0.010000",
        "time_split_auc": "0.730000",
        "submission_path": submission_path,
        "conclusion": "baseline",
    }


def test_create_experiment_id_includes_clean_stage_name() -> None:
    experiment_id = create_experiment_id("LightGBM Baseline")

    assert experiment_id.startswith("lightgbm_baseline_")


def test_validate_experiment_record_rejects_missing_required_field() -> None:
    record = make_record()
    record.pop("model")

    with pytest.raises(ValueError, match="missing required fields"):
        validate_experiment_record(record)


def test_validate_experiment_record_rejects_bad_datetime_and_auc() -> None:
    record = make_record()
    record["created_at"] = "not-a-date"
    with pytest.raises(ValueError, match="ISO datetime"):
        validate_experiment_record(record)

    record = make_record()
    record["cv_auc_mean"] = "1.2"
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_experiment_record(record)


def test_append_experiment_record_writes_header_and_rejects_duplicate_submission(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "experiment_log.csv"
    record = make_record()

    append_experiment_record(record, log_path)

    written = pd.read_csv(log_path)
    assert written.columns.tolist() == EXPERIMENT_FIELDS
    assert written.loc[0, "experiment_id"] == "baseline_001"

    duplicate_submission_record = make_record()
    duplicate_submission_record["experiment_id"] = "baseline_002"
    with pytest.raises(ValueError, match="submission_path already exists"):
        append_experiment_record(duplicate_submission_record, log_path)

    duplicate_id_record = make_record("outputs/submissions/another.csv")
    with pytest.raises(ValueError, match="experiment_id already exists"):
        append_experiment_record(duplicate_id_record, log_path)


def test_write_experiment_note_creates_markdown_file(tmp_path: Path) -> None:
    path = write_experiment_note(make_record(), "note body", tmp_path)

    assert path.name == "baseline_001.md"
    assert "note body" in path.read_text(encoding="utf-8")
