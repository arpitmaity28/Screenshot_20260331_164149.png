"""Model training and selection for procurement delay prediction."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

from feature_engineering import prepare_features


def _classification_metrics(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def _regression_metrics(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    return {"rmse": rmse, "mae": mae}


def train_and_select_models(
    df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train baseline and advanced models and select best performers."""
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=random_state,
        stratify=df["Is_Late"],
    )

    X_train, y_cls_train, y_reg_train, preprocessor = prepare_features(train_df, fit=True)
    X_test, y_cls_test, y_reg_test, _ = prepare_features(
        test_df,
        fit=False,
        preprocessor=preprocessor,
    )

    if y_cls_train is None or y_cls_test is None or y_reg_train is None or y_reg_test is None:
        raise ValueError("Training data must include Is_Late and Actual_Delay_Days targets.")

    logistic = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    xgb_classifier = XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        eval_metric="logloss",
    )

    logistic.fit(X_train, y_cls_train)
    xgb_classifier.fit(X_train, y_cls_train)

    cls_metrics = {
        "logistic_regression": _classification_metrics(logistic, X_test, y_cls_test),
        "xgboost_classifier": _classification_metrics(xgb_classifier, X_test, y_cls_test),
    }

    best_cls_name = max(
        cls_metrics,
        key=lambda k: (cls_metrics[k]["roc_auc"], cls_metrics[k]["accuracy"]),
    )
    best_cls_model = logistic if best_cls_name == "logistic_regression" else xgb_classifier

    linear = LinearRegression()
    xgb_regressor = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.85,
        random_state=random_state,
        objective="reg:squarederror",
    )

    linear.fit(X_train, y_reg_train)
    xgb_regressor.fit(X_train, y_reg_train)

    reg_metrics = {
        "linear_regression": _regression_metrics(linear, X_test, y_reg_test),
        "xgboost_regressor": _regression_metrics(xgb_regressor, X_test, y_reg_test),
    }

    best_reg_name = min(
        reg_metrics,
        key=lambda k: (reg_metrics[k]["rmse"], reg_metrics[k]["mae"]),
    )
    best_reg_model = linear if best_reg_name == "linear_regression" else xgb_regressor

    return {
        "classifier": {
            "model": best_cls_model,
            "preprocessor": preprocessor,
            "model_name": best_cls_name,
            "metrics": cls_metrics[best_cls_name],
        },
        "regressor": {
            "model": best_reg_model,
            "preprocessor": preprocessor,
            "model_name": best_reg_name,
            "metrics": reg_metrics[best_reg_name],
        },
        "all_metrics": {
            "classification": cls_metrics,
            "regression": reg_metrics,
        },
    }


def predict_order_delay(
    order_df: pd.DataFrame,
    classifier_bundle: Dict[str, Any],
    regressor_bundle: Dict[str, Any],
) -> Tuple[float, float]:
    """Predict delay probability and expected delay days for a single order."""
    cls_preprocessor = classifier_bundle["preprocessor"]
    reg_preprocessor = regressor_bundle["preprocessor"]

    X_cls, _, _, _ = prepare_features(order_df, fit=False, preprocessor=cls_preprocessor)
    X_reg, _, _, _ = prepare_features(order_df, fit=False, preprocessor=reg_preprocessor)

    probability_late = float(classifier_bundle["model"].predict_proba(X_cls)[0, 1])
    expected_delay_days = float(regressor_bundle["model"].predict(X_reg)[0])
    expected_delay_days = max(0.0, expected_delay_days)

    return probability_late, expected_delay_days
