from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import EXPERIMENT_LOG_PATH, EXPERIMENT_NOTES_DIR

EXPERIMENT_FIELDS = [
    "experiment_id",
    "created_at",
    "stage",
    "feature_set",
    "model",
    "params",
    "validation",
    "cv_auc_mean",
    "cv_auc_std",
    "time_split_auc",
    "submission_path",
    "conclusion",
]


def create_experiment_id(stage: str) -> str:
    clean_stage = "".join(char if char.isalnum() else "_" for char in stage.lower()).strip("_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{clean_stage}_{timestamp}"


def validate_experiment_record(record: dict[str, Any]) -> None:
    missing = [field for field in EXPERIMENT_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Experiment record is missing required fields: {missing}")
    required_non_empty = [
        "experiment_id",
        "created_at",
        "stage",
        "feature_set",
        "model",
        "validation",
    ]
    empty = [field for field in required_non_empty if record[field] in {None, ""}]
    if empty:
        raise ValueError(f"Experiment record has empty required fields: {empty}")
    try:
        datetime.fromisoformat(str(record["created_at"]))
    except ValueError as exc:
        raise ValueError("created_at must be an ISO datetime string") from exc
    for field in ["cv_auc_mean", "cv_auc_std", "time_split_auc"]:
        value = record.get(field)
        if value is None or value == "":
            continue
        numeric_value = float(str(value))
        if field != "cv_auc_std" and not 0 <= numeric_value <= 1:
            raise ValueError(f"{field} must be in [0, 1]")
        if field == "cv_auc_std" and numeric_value < 0:
            raise ValueError("cv_auc_std must be non-negative")


def append_experiment_record(
    record: dict[str, Any],
    log_path: str | Path = EXPERIMENT_LOG_PATH,
) -> Path:
    validate_experiment_record(record)
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {field: record.get(field, "") for field in EXPERIMENT_FIELDS}
    if path.exists():
        existing = pd.read_csv(path)
        experiment_id = str(row["experiment_id"])
        if experiment_id in existing["experiment_id"].astype(str).tolist():
            raise ValueError(f"experiment_id already exists in experiment log: {experiment_id}")
        submission_path = str(row["submission_path"])
        if submission_path and submission_path in existing["submission_path"].astype(str).tolist():
            raise ValueError(f"submission_path already exists in experiment log: {submission_path}")
        output = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        output = pd.DataFrame([row], columns=EXPERIMENT_FIELDS)
    output.to_csv(path, index=False)
    return path


def write_experiment_note(
    record: dict[str, Any],
    note_text: str,
    note_dir: str | Path = EXPERIMENT_NOTES_DIR,
) -> Path:
    experiment_id = str(record.get("experiment_id", "experiment"))
    path = Path(note_dir) / f"{experiment_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"# 实验记录：{experiment_id}"
    path.write_text(f"{title}\n\n{note_text.rstrip()}\n", encoding="utf-8")
    return path
