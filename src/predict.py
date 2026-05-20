from __future__ import annotations

import shutil
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import ID_COL, SUBMISSIONS_DIR, TARGET_COL


def build_submission(
    test_ids: pd.Series | Iterable[int], predictions: Iterable[float]
) -> pd.DataFrame:
    return pd.DataFrame({ID_COL: pd.Series(test_ids).to_numpy(), TARGET_COL: list(predictions)})


def validate_submission(
    submission: pd.DataFrame,
    sample_submit: pd.DataFrame,
    test_ids: pd.Series | Iterable[int],
) -> None:
    if list(submission.columns) != [ID_COL, TARGET_COL]:
        raise ValueError(f"Submission columns must be exactly {[ID_COL, TARGET_COL]}")
    expected_ids = pd.Series(test_ids).reset_index(drop=True)
    if len(submission) != len(expected_ids):
        raise ValueError(f"Submission rows {len(submission)} != expected rows {len(expected_ids)}")
    if len(sample_submit) != len(expected_ids):
        raise ValueError("Sample submit rows must match test rows")
    if expected_ids.duplicated().any():
        raise ValueError("Test ids must be unique")
    if submission[ID_COL].duplicated().any():
        raise ValueError("Submission ids must be unique")
    if not submission[ID_COL].reset_index(drop=True).equals(expected_ids):
        raise ValueError("Submission id order must match test id order")
    if list(sample_submit.columns) != [ID_COL, TARGET_COL]:
        raise ValueError(f"Sample submit columns must be exactly {[ID_COL, TARGET_COL]}")
    if not sample_submit[ID_COL].reset_index(drop=True).equals(expected_ids):
        raise ValueError("Sample submit id order must match test id order")
    probabilities = pd.to_numeric(submission[TARGET_COL], errors="coerce")
    if probabilities.isna().any():
        raise ValueError("Submission probabilities contain NaN or non-numeric values")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Submission probabilities must be in [0, 1]")


def save_submission(
    submission: pd.DataFrame,
    output_dir: str | Path = SUBMISSIONS_DIR,
    experiment_id: str | None = None,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    suffix = experiment_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_path / f"submission_{suffix}.csv"
    submission.to_csv(path, index=False)
    latest_path = output_path / "submission.csv"
    shutil.copyfile(path, latest_path)
    return path
