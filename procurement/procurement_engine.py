"""Production-style procurement lead-time risk and delay propagation engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional

import pandas as pd

from data_loader import load_data
from delay_simulation import simulate_delay_propagation
from model_training import predict_order_delay, train_and_select_models
from model_utils import load_model, save_model


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
CLASSIFIER_PATH = MODELS_DIR / "late_classifier.pkl"
REGRESSOR_PATH = MODELS_DIR / "delay_regressor.pkl"

REQUIRED_ORDER_FIELDS = [
    "Vendor_ID",
    "Material_Type",
    "Order_Quantity",
    "Project_Phase",
    "Region",
    "Vendor_Reliability_Score",
    "Distance_From_Supplier",
    "Lead_Time_Promised",
    "Season",
    "Schedule_Slack_Days",
]


def _models_exist() -> bool:
    return CLASSIFIER_PATH.exists() and REGRESSOR_PATH.exists()


def get_or_train_models(dataset: pd.DataFrame) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load trained models if available, otherwise train and persist them."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if _models_exist():
        classifier_bundle = load_model(str(CLASSIFIER_PATH))
        regressor_bundle = load_model(str(REGRESSOR_PATH))
        return classifier_bundle, regressor_bundle

    model_artifacts = train_and_select_models(dataset)
    classifier_bundle = model_artifacts["classifier"]
    regressor_bundle = model_artifacts["regressor"]

    save_model(classifier_bundle, str(CLASSIFIER_PATH))
    save_model(regressor_bundle, str(REGRESSOR_PATH))

    return classifier_bundle, regressor_bundle


def _build_recommended_action(
    probability_late: float,
    expected_delay_days: float,
    schedule_slack_days: float,
    vendor_reliability_score: float,
) -> str:
    actions: list[str] = []

    if probability_late > 0.7:
        actions.append("Consider alternate vendor sourcing to reduce disruption risk.")
    if expected_delay_days > schedule_slack_days:
        actions.append("Expedite shipment and activate buffer logistics for this order.")
    if vendor_reliability_score < 4:
        actions.append("Initiate supplier reliability review and corrective action plan.")

    if not actions:
        return "Maintain current procurement plan with active schedule monitoring."

    return " ".join(actions)


def evaluate_procurement(
    order_input: Dict[str, Any],
    mode: Literal["synthetic", "csv"] = "synthetic",
    csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate procurement order risk and propagated schedule impact."""
    missing_fields = [field for field in REQUIRED_ORDER_FIELDS if field not in order_input]
    if missing_fields:
        raise ValueError(f"Missing required order_input fields: {missing_fields}")

    dataset = load_data(source=mode, csv_path=csv_path)
    classifier_bundle, regressor_bundle = get_or_train_models(dataset)

    order_df = pd.DataFrame([order_input])
    probability_late, expected_delay_days = predict_order_delay(
        order_df,
        classifier_bundle,
        regressor_bundle,
    )

    schedule_slack_days = float(order_input["Schedule_Slack_Days"])
    simulation = simulate_delay_propagation(
        predicted_delay_days=expected_delay_days,
        schedule_slack_days=schedule_slack_days,
        n_runs=1000,
        random_state=42,
    )

    recommended_action = _build_recommended_action(
        probability_late=probability_late,
        expected_delay_days=expected_delay_days,
        schedule_slack_days=schedule_slack_days,
        vendor_reliability_score=float(order_input["Vendor_Reliability_Score"]),
    )

    return {
        "probability_late": float(round(probability_late, 4)),
        "expected_delay_days": float(round(expected_delay_days, 4)),
        "expected_project_delay": float(round(float(simulation["expected_project_delay"]), 4)),
        "p90_delay": float(round(float(simulation["p90_delay"]), 4)),
        "risk_level": simulation["risk_level"],
        "recommended_action": recommended_action,
    }
