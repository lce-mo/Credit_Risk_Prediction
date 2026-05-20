from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import N_SPLITS, RANDOM_SEED


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_idx: np.ndarray
    valid_idx: np.ndarray

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.train_idx
        yield self.valid_idx


def make_stratified_folds(
    y: pd.Series | np.ndarray,
    n_splits: int = N_SPLITS,
    random_seed: int = RANDOM_SEED,
) -> list[Fold]:
    labels = pd.Series(y).reset_index(drop=True)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(labels) < n_splits:
        raise ValueError("n_splits cannot exceed number of samples")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    return [
        Fold(fold_id=fold_id, train_idx=train_idx, valid_idx=valid_idx)
        for fold_id, (train_idx, valid_idx) in enumerate(
            splitter.split(np.zeros(len(labels)), labels), start=1
        )
    ]


def make_time_split(
    issue_date: pd.Series, valid_ratio: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio must be between 0 and 1")
    if len(issue_date) < 2:
        raise ValueError("issue_date must contain at least two rows")
    dates = _parse_dates(issue_date)
    if dates.isna().any():
        raise ValueError("issue_date contains unparsable values")
    ordered_idx = np.argsort(dates.to_numpy())
    valid_size = max(1, int(np.ceil(len(ordered_idx) * valid_ratio)))
    if valid_size >= len(ordered_idx):
        raise ValueError("time split would leave no training rows")
    train_idx = np.sort(ordered_idx[:-valid_size])
    valid_idx = np.sort(ordered_idx[-valid_size:])
    return train_idx, valid_idx


def calc_auc(
    y_true: pd.Series | np.ndarray | list[int], y_pred: pd.Series | np.ndarray | list[float]
) -> float:
    labels = pd.Series(y_true)
    if labels.nunique(dropna=False) < 2:
        raise ValueError("AUC requires at least two target classes")
    return float(roc_auc_score(labels, y_pred))


def validate_folds(folds: list[Fold], y: pd.Series | np.ndarray, tolerance: float = 0.2) -> None:
    labels = pd.Series(y).reset_index(drop=True)
    n_samples = len(labels)
    seen_valid: list[int] = []
    global_rate = float(labels.mean())
    for fold in folds:
        fold_id = fold.fold_id
        train_idx = fold.train_idx
        valid_idx = fold.valid_idx
        if set(train_idx).intersection(set(valid_idx)):
            raise ValueError(f"Fold {fold_id} train and valid indices overlap")
        seen_valid.extend(valid_idx.tolist())
        fold_rate = float(labels.iloc[valid_idx].mean())
        if abs(fold_rate - global_rate) > tolerance:
            raise ValueError(
                f"Fold {fold_id} target rate {fold_rate:.6f} differs from global {global_rate:.6f}"
            )
    if sorted(seen_valid) != list(range(n_samples)):
        raise ValueError("Validation folds do not cover each sample exactly once")


def validate_time_split(
    issue_date: pd.Series, train_idx: np.ndarray, valid_idx: np.ndarray
) -> None:
    if len(train_idx) == 0 or len(valid_idx) == 0:
        raise ValueError("Time split requires non-empty train and validation indices")
    dates = _parse_dates(issue_date)
    if dates.isna().any():
        raise ValueError("issue_date contains unparsable values")
    if dates.iloc[train_idx].max() > dates.iloc[valid_idx].min():
        raise ValueError("Time split has training rows later than validation rows")


def _parse_dates(issue_date: pd.Series) -> pd.Series:
    return pd.to_datetime(issue_date, errors="coerce", format="mixed")
