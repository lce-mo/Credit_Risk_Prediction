from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import src.train_baseline as train_baseline
from src.train_baseline import _display_path, _sample_raw_data, parse_args
from tests.conftest import make_raw_data


def test_parse_args_accepts_smoke_test_controls() -> None:
    args = parse_args(["--n-estimators", "3", "--n-splits", "2", "--sample-rows", "100"])

    assert args.n_estimators == 3
    assert args.n_splits == 2
    assert args.sample_rows == 100


def test_sample_raw_data_keeps_test_and_submit_frames_unchanged() -> None:
    raw_data = make_raw_data()

    sampled = _sample_raw_data(raw_data, sample_rows=2)

    assert len(sampled["train"]) == 2
    assert sampled["test"].equals(raw_data["test"])
    assert sampled["sample_submit"].equals(raw_data["sample_submit"])


def test_sample_raw_data_rejects_non_positive_rows() -> None:
    with pytest.raises(ValueError, match="positive"):
        _sample_raw_data(make_raw_data(), sample_rows=0)


def test_display_path_prefers_project_relative_path(tmp_path: Path) -> None:
    project_file = Path.cwd() / "outputs" / "submissions" / "submission.csv"

    assert _display_path(project_file) == "outputs/submissions/submission.csv"
    assert _display_path(tmp_path / "external.csv").endswith("external.csv")


def test_main_wires_baseline_flow_with_time_split_and_experiment_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {"fold_lengths": [], "records": []}
    raw_data = make_raw_data()

    def fake_train_lgbm_cv(
        feature_bundle: dict[str, Any],
        folds: list[Any],
        params: dict[str, Any],
        experiment_id: str,
        save_artifacts: bool = True,
    ) -> dict[str, Any]:
        calls["fold_lengths"].append(len(folds))
        n_train = len(feature_bundle["X_train"])
        n_test = len(feature_bundle["X_test"])
        return {
            "models": [],
            "oof_pred": np.linspace(0.1, 0.9, n_train),
            "test_pred": np.full(n_test, 0.5),
            "fold_aucs": [0.7] * len(folds),
            "cv_auc_mean": 0.7,
            "cv_auc_std": 0.0,
            "feature_importance": pd.DataFrame(),
            "params": params,
        }

    def fake_append(record: dict[str, Any], log_path: str | Path) -> Path:
        calls["records"].append(record)
        return Path(log_path)

    monkeypatch.setattr(train_baseline, "load_raw_data", lambda: raw_data)
    monkeypatch.setattr(train_baseline, "train_lgbm_cv", fake_train_lgbm_cv)
    monkeypatch.setattr(train_baseline, "SUBMISSIONS_DIR", tmp_path)
    monkeypatch.setattr(train_baseline, "EXPERIMENT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(train_baseline, "append_experiment_record", fake_append)
    monkeypatch.setattr(
        train_baseline, "write_experiment_note", lambda record, note: tmp_path / "note.md"
    )

    train_baseline.main(["--n-estimators", "3", "--n-splits", "2", "--experiment-id", "smoke"])

    assert calls["fold_lengths"] == [2, 1]
    assert calls["records"][0]["experiment_id"] == "smoke"
    assert calls["records"][0]["time_split_auc"] == "0.700000"
    assert (tmp_path / "submission_smoke.csv").is_file()
