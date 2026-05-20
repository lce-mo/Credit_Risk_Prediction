from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.predict import build_submission, save_submission, validate_submission


def test_build_and_validate_submission_accepts_valid_predictions(tmp_path: Path) -> None:
    test_ids = pd.Series([10, 11, 12])
    sample_submit = pd.DataFrame({"id": test_ids, "isDefault": [0.5, 0.5, 0.5]})
    submission = build_submission(test_ids, [0.1, 0.2, 0.3])

    validate_submission(submission, sample_submit, test_ids)
    path = save_submission(submission, tmp_path, "exp001")

    assert path.name == "submission_exp001.csv"
    assert (tmp_path / "submission.csv").is_file()


def test_validate_submission_rejects_probability_out_of_range() -> None:
    test_ids = pd.Series([10, 11])
    sample_submit = pd.DataFrame({"id": test_ids, "isDefault": [0.5, 0.5]})
    submission = build_submission(test_ids, [0.2, 1.2])

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_submission(submission, sample_submit, test_ids)


def test_validate_submission_rejects_wrong_id_order() -> None:
    test_ids = pd.Series([10, 11])
    sample_submit = pd.DataFrame({"id": test_ids, "isDefault": [0.5, 0.5]})
    submission = pd.DataFrame({"id": [11, 10], "isDefault": [0.2, 0.3]})

    with pytest.raises(ValueError, match="id order"):
        validate_submission(submission, sample_submit, test_ids)


def test_validate_submission_rejects_bad_sample_submit_ids() -> None:
    test_ids = pd.Series([10, 11])
    sample_submit = pd.DataFrame({"id": [11, 10], "isDefault": [0.5, 0.5]})
    submission = build_submission(test_ids, [0.2, 0.3])

    with pytest.raises(ValueError, match="Sample submit id order"):
        validate_submission(submission, sample_submit, test_ids)


def test_validate_submission_rejects_duplicate_ids() -> None:
    test_ids = pd.Series([10, 10])
    sample_submit = pd.DataFrame({"id": test_ids, "isDefault": [0.5, 0.5]})
    submission = build_submission(test_ids, [0.2, 0.3])

    with pytest.raises(ValueError, match="unique"):
        validate_submission(submission, sample_submit, test_ids)
