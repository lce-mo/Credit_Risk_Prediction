from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.config import ID_COL, TARGET_COL


def average_prediction_frames(prediction_frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not prediction_frames:
        raise ValueError("prediction_frames must not be empty")
    base = prediction_frames[0]
    _validate_prediction_frame(base)
    ids = base[ID_COL].reset_index(drop=True)
    prediction_columns = []
    for index, frame in enumerate(prediction_frames, start=1):
        _validate_prediction_frame(frame)
        if not frame[ID_COL].reset_index(drop=True).equals(ids):
            raise ValueError(f"Prediction frame {index} has different id order")
        prediction_columns.append(pd.to_numeric(frame[TARGET_COL], errors="coerce"))
    averaged = pd.concat(prediction_columns, axis=1).mean(axis=1).clip(0, 1)
    return pd.DataFrame({ID_COL: ids, TARGET_COL: averaged})


def _validate_prediction_frame(frame: pd.DataFrame) -> None:
    if list(frame.columns) != [ID_COL, TARGET_COL]:
        raise ValueError(f"Prediction frame columns must be {[ID_COL, TARGET_COL]}")
    probabilities = pd.to_numeric(frame[TARGET_COL], errors="coerce")
    if probabilities.isna().any() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Prediction probabilities must be numeric and in [0, 1]")
