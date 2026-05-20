from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import ID_COL, SAMPLE_SUBMIT_PATH, TARGET_COL, TEST_PATH, TRAIN_PATH

RawDataBundle = dict[str, pd.DataFrame]


def read_csv_checked(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise ValueError(f"CSV file is empty: {csv_path}")
    try:
        frame = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file has no parseable rows: {csv_path}") from exc
    if frame.empty:
        raise ValueError(f"CSV file has no data rows: {csv_path}")
    return frame


def load_raw_data(
    train_path: str | Path = TRAIN_PATH,
    test_path: str | Path = TEST_PATH,
    sample_submit_path: str | Path = SAMPLE_SUBMIT_PATH,
) -> RawDataBundle:
    train = read_csv_checked(train_path)
    test = read_csv_checked(test_path)
    sample_submit = read_csv_checked(sample_submit_path)

    if TARGET_COL not in train.columns:
        raise ValueError(f"Training data must contain target column {TARGET_COL!r}")
    if TARGET_COL in test.columns:
        raise ValueError(f"Test data must not contain target column {TARGET_COL!r}")
    expected_submit_columns = [ID_COL, TARGET_COL]
    if list(sample_submit.columns) != expected_submit_columns:
        raise ValueError(
            "Sample submit columns must be exactly "
            f"{expected_submit_columns}, got {list(sample_submit.columns)}"
        )
    return {"train": train, "test": test, "sample_submit": sample_submit}


def main() -> None:
    raw_data = load_raw_data()
    for name, frame in raw_data.items():
        print(f"{name}: rows={len(frame)}, cols={len(frame.columns)}")


if __name__ == "__main__":
    main()
