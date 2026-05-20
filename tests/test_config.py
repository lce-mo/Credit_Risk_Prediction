from __future__ import annotations

from pathlib import Path

from pytest import MonkeyPatch

from src import config


def test_core_constants_match_project_contract() -> None:
    assert config.TARGET_COL == "isDefault"
    assert config.ID_COL == "id"
    assert config.DATE_COL == "issueDate"
    assert config.RANDOM_SEED == 2026
    assert config.N_SPLITS == 5
    assert config.METRIC == "auc"


def test_ensure_directories_creates_project_managed_paths(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    managed_paths = {
        "PROCESSED_DATA_DIR": tmp_path / "data" / "processed",
        "EXPERIMENTS_DIR": tmp_path / "experiments",
        "EXPERIMENT_NOTES_DIR": tmp_path / "experiments" / "notes",
        "NOTEBOOKS_DIR": tmp_path / "notebooks",
        "OUTPUTS_DIR": tmp_path / "outputs",
        "MODELS_DIR": tmp_path / "outputs" / "models",
        "PREDICTIONS_DIR": tmp_path / "outputs" / "predictions",
        "SUBMISSIONS_DIR": tmp_path / "outputs" / "submissions",
        "FIGURES_DIR": tmp_path / "outputs" / "figures",
    }
    for name, path in managed_paths.items():
        monkeypatch.setattr(config, name, path)

    config.ensure_directories()

    assert all(path.is_dir() for path in managed_paths.values())
