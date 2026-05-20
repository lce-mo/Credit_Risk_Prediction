from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FeatureBundle
from src.model_lgbm import get_default_lgbm_params, train_lgbm_cv
from src.validation import make_stratified_folds


def make_feature_bundle() -> FeatureBundle:
    X_train = pd.DataFrame(
        {
            "feature_a": np.arange(20, dtype=float),
            "feature_b": [0.0, 1.0] * 10,
        }
    )
    y_train = pd.Series([0, 1] * 10)
    X_test = pd.DataFrame({"feature_a": [1.0, 2.0, 3.0], "feature_b": [0.0, 1.0, 0.0]})
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "feature_names": X_train.columns.tolist(),
    }


def test_get_default_lgbm_params_uses_binary_auc_contract() -> None:
    params = get_default_lgbm_params()

    assert params["objective"] == "binary"
    assert params["metric"] == "auc"
    assert params["random_state"] == 2026


def test_train_lgbm_cv_returns_predictions_auc_and_importance() -> None:
    feature_bundle = make_feature_bundle()
    folds = make_stratified_folds(feature_bundle["y_train"], n_splits=2, random_seed=2026)

    result = train_lgbm_cv(
        feature_bundle,
        folds,
        params={
            "n_estimators": 5,
            "early_stopping_rounds": 0,
            "min_child_samples": 1,
            "num_leaves": 3,
            "n_jobs": 1,
        },
        save_artifacts=False,
    )

    assert len(result["oof_pred"]) == 20
    assert len(result["test_pred"]) == 3
    assert all(0.0 <= pred <= 1.0 for pred in result["test_pred"])
    assert len(result["fold_aucs"]) == 2
    assert set(result["feature_importance"]["feature"].tolist()) == {"feature_a", "feature_b"}
