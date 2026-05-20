from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    METRIC,
    MODELS_DIR,
    PREDICTIONS_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.features import FeatureBundle
from src.validation import Fold, calc_auc


def get_default_lgbm_params() -> dict[str, Any]:
    return {
        "objective": "binary",
        "metric": METRIC,
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "n_estimators": 200,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
        "early_stopping_rounds": 30,
    }


def train_lgbm_cv(
    feature_bundle: FeatureBundle,
    folds: list[Fold],
    params: dict[str, Any] | None = None,
    experiment_id: str = "baseline",
    save_artifacts: bool = True,
) -> dict[str, Any]:
    model_params = get_default_lgbm_params()
    if params:
        model_params.update(params)
    early_stopping_rounds = int(model_params.pop("early_stopping_rounds", 0) or 0)

    X_train = feature_bundle["X_train"]
    y_train = feature_bundle["y_train"]
    X_test = feature_bundle["X_test"]
    feature_names = feature_bundle["feature_names"]

    oof_pred = np.zeros(len(X_train), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_aucs: list[float] = []
    feature_importance = pd.DataFrame(
        {"feature": feature_names, "importance": np.zeros(len(feature_names))}
    )
    models: list[lgb.LGBMClassifier] = []

    if save_artifacts:
        ensure_directories()

    for fold in folds:
        fold_id = fold.fold_id
        train_idx = fold.train_idx
        valid_idx = fold.valid_idx
        model = lgb.LGBMClassifier(**model_params)
        callbacks: list[Callable[..., Any]] = [lgb.log_evaluation(period=0)]
        if early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
        model.fit(
            X_train.iloc[train_idx],
            y_train.iloc[train_idx],
            eval_set=[(X_train.iloc[valid_idx], y_train.iloc[valid_idx])],
            eval_metric="auc",
            callbacks=callbacks,
        )
        valid_pred = model.predict_proba(X_train.iloc[valid_idx])[:, 1]
        fold_auc = calc_auc(y_train.iloc[valid_idx], valid_pred)
        oof_pred[valid_idx] = valid_pred
        test_pred += model.predict_proba(X_test)[:, 1] / len(folds)
        fold_aucs.append(fold_auc)
        feature_importance["importance"] += model.feature_importances_ / len(folds)
        models.append(model)
        print(f"fold={fold_id}, auc={fold_auc:.6f}")
        if save_artifacts:
            model_path = MODELS_DIR / f"{experiment_id}_fold{fold_id}.pkl"
            with model_path.open("wb") as file:
                pickle.dump(model, file)

    test_pred = np.clip(test_pred, 0, 1)
    oof_pred = np.clip(oof_pred, 0, 1)
    cv_auc_mean = float(np.mean(fold_aucs))
    cv_auc_std = float(np.std(fold_aucs))
    result = {
        "models": models,
        "oof_pred": oof_pred,
        "test_pred": test_pred,
        "fold_aucs": fold_aucs,
        "cv_auc_mean": cv_auc_mean,
        "cv_auc_std": cv_auc_std,
        "feature_importance": feature_importance.sort_values("importance", ascending=False),
        "params": model_params | {"early_stopping_rounds": early_stopping_rounds},
    }
    print(f"cv_auc_mean={cv_auc_mean:.6f}, cv_auc_std={cv_auc_std:.6f}")
    if save_artifacts:
        _save_prediction_artifacts(result, experiment_id)
    return result


def _save_prediction_artifacts(result: dict[str, Any], experiment_id: str) -> None:
    Path(PREDICTIONS_DIR).mkdir(parents=True, exist_ok=True)
    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"oof_pred": result["oof_pred"]}).to_csv(
        PREDICTIONS_DIR / f"{experiment_id}_oof.csv", index=False
    )
    pd.DataFrame({"test_pred": result["test_pred"]}).to_csv(
        PREDICTIONS_DIR / f"{experiment_id}_test_pred.csv", index=False
    )
    result["feature_importance"].to_csv(
        PREDICTIONS_DIR / f"{experiment_id}_feature_importance.csv", index=False
    )
