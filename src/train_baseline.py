from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import (
    DATE_COL,
    EXPERIMENT_LOG_PATH,
    N_SPLITS,
    RANDOM_SEED,
    SUBMISSIONS_DIR,
    TARGET_COL,
    ensure_directories,
)
from src.data_io import load_raw_data
from src.experiment import append_experiment_record, create_experiment_id, write_experiment_note
from src.features import build_features
from src.model_lgbm import get_default_lgbm_params, train_lgbm_cv
from src.predict import build_submission, save_submission, validate_submission
from src.validation import Fold, make_stratified_folds, make_time_split


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train reproducible LightGBM baseline.")
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--skip-time-split", action="store_true")
    parser.add_argument("--experiment-id", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_directories()
    raw_data = load_raw_data()
    if args.sample_rows is not None:
        raw_data = _sample_raw_data(raw_data, args.sample_rows)

    experiment_id = args.experiment_id or create_experiment_id("baseline")
    feature_bundle = build_features(raw_data)
    params = get_default_lgbm_params()
    if args.n_estimators is not None:
        params["n_estimators"] = args.n_estimators
        params["early_stopping_rounds"] = min(30, max(5, args.n_estimators // 5))
    folds = make_stratified_folds(
        feature_bundle["y_train"], n_splits=args.n_splits, random_seed=RANDOM_SEED
    )
    result = train_lgbm_cv(feature_bundle, folds, params=params, experiment_id=experiment_id)

    time_split_auc = ""
    if not args.skip_time_split and DATE_COL in raw_data["train"].columns:
        train_idx, valid_idx = make_time_split(raw_data["train"][DATE_COL])
        time_result = train_lgbm_cv(
            feature_bundle,
            [Fold(fold_id=1, train_idx=train_idx, valid_idx=valid_idx)],
            params=params,
            experiment_id=f"{experiment_id}_time",
            save_artifacts=False,
        )
        time_split_auc = f"{time_result['fold_aucs'][0]:.6f}"
        print(f"time_split_auc={time_split_auc}")

    submission = build_submission(raw_data["test"]["id"], result["test_pred"])
    validate_submission(submission, raw_data["sample_submit"], raw_data["test"]["id"])
    submission_path = save_submission(submission, SUBMISSIONS_DIR, experiment_id)

    record = {
        "experiment_id": experiment_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "baseline",
        "feature_set": "baseline",
        "model": "lightgbm",
        "params": json.dumps(result["params"], ensure_ascii=False, sort_keys=True),
        "validation": f"stratified_{args.n_splits}_fold",
        "cv_auc_mean": f"{result['cv_auc_mean']:.6f}",
        "cv_auc_std": f"{result['cv_auc_std']:.6f}",
        "time_split_auc": time_split_auc,
        "submission_path": str(submission_path),
        "conclusion": "第一版可复现 LightGBM baseline。",
    }
    append_experiment_record(record, EXPERIMENT_LOG_PATH)
    write_experiment_note(
        record,
        "\n".join(
            [
                "## Baseline 结果",
                "",
                f"- 分层 K 折 AUC 均值：{result['cv_auc_mean']:.6f}",
                f"- 分层 K 折 AUC 标准差：{result['cv_auc_std']:.6f}",
                f"- 时间切分 AUC：{time_split_auc or '未运行'}",
                f"- 提交文件：{submission_path}",
            ]
        ),
    )
    print(f"submission_path={_display_path(submission_path)}")


def _sample_raw_data(
    raw_data: dict[str, pd.DataFrame], sample_rows: int
) -> dict[str, pd.DataFrame]:
    train = raw_data["train"]
    if sample_rows <= 0:
        raise ValueError("sample_rows must be positive")
    if sample_rows >= len(train):
        return raw_data
    sampled_parts = []
    for _, group in train.groupby(TARGET_COL):
        group_rows = max(1, int(round(sample_rows * len(group) / len(train))))
        sampled_parts.append(group.sample(n=group_rows, random_state=RANDOM_SEED))
    sampled_train = pd.concat(sampled_parts, ignore_index=True)
    sampled_train = sampled_train.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return {
        "train": sampled_train,
        "test": raw_data["test"],
        "sample_submit": raw_data["sample_submit"],
    }


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    main()
