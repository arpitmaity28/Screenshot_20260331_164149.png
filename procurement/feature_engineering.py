"""Feature engineering utilities for procurement delay models."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = [
    "Vendor_ID",
    "Material_Type",
    "Project_Phase",
    "Region",
    "Season",
]

NUMERIC_FEATURES = [
    "Order_Quantity",
    "Vendor_Reliability_Score",
    "Distance_From_Supplier",
    "Lead_Time_Promised",
    "Schedule_Slack_Days",
    "distance_vendor_risk",
    "lead_time_pressure",
]


def _build_one_hot_encoder() -> OneHotEncoder:
    """Create a compatible one-hot encoder for multiple scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features capturing risk and lead-time pressure."""
    out = df.copy()
    out["distance_vendor_risk"] = (
        out["Distance_From_Supplier"] * (10 - out["Vendor_Reliability_Score"])
    )
    out["lead_time_pressure"] = out["Order_Quantity"] / np.maximum(
        1.0, out["Lead_Time_Promised"]
    )
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build column transformer to encode categorical and normalize numeric features."""
    return ColumnTransformer(
        transformers=[
            ("cat", _build_one_hot_encoder(), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def prepare_features(
    df: pd.DataFrame,
    fit: bool = True,
    preprocessor: Optional[ColumnTransformer] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], ColumnTransformer]:
    """Prepare model-ready matrix X and optional targets.

    Returns
    -------
    X : np.ndarray
        Processed feature matrix.
    y_cls : Optional[np.ndarray]
        Classification target if available.
    y_reg : Optional[np.ndarray]
        Regression target if available.
    preprocessor : ColumnTransformer
        Fitted preprocessor.
    """
    data = add_interaction_features(df)
    feature_frame = data[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()

    if fit:
        preprocessor = build_preprocessor()
        X = preprocessor.fit_transform(feature_frame)
    else:
        if preprocessor is None:
            raise ValueError("preprocessor is required when fit=False.")
        X = preprocessor.transform(feature_frame)

    y_cls = data["Is_Late"].to_numpy() if "Is_Late" in data.columns else None
    y_reg = (
        data["Actual_Delay_Days"].to_numpy() if "Actual_Delay_Days" in data.columns else None
    )

    return np.asarray(X), y_cls, y_reg, preprocessor
