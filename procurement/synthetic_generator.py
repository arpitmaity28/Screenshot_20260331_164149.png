"""Synthetic procurement data generation for construction lead-time risk."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


MATERIAL_TYPES: List[str] = ["Steel", "Cement", "Rebar", "Transformer", "HVAC"]
PROJECT_PHASES: List[str] = ["Foundation", "Structure", "Finishing"]
REGIONS: List[str] = ["North", "South", "East", "West", "Central"]
SEASONS: List[str] = ["Monsoon", "Summer", "Winter"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_procurement_data(
    n_rows: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic procurement data with realistic delay relationships."""
    if n_rows < 3000 or n_rows > 5000:
        raise ValueError("n_rows must be between 3000 and 5000.")

    rng = np.random.default_rng(random_state)

    vendor_ids = [f"V{v:03d}" for v in rng.integers(1, 251, size=n_rows)]
    material = rng.choice(MATERIAL_TYPES, size=n_rows, p=[0.26, 0.24, 0.2, 0.14, 0.16])
    project_phase = rng.choice(PROJECT_PHASES, size=n_rows, p=[0.3, 0.45, 0.25])
    region = rng.choice(REGIONS, size=n_rows, p=[0.22, 0.2, 0.18, 0.2, 0.2])
    season = rng.choice(SEASONS, size=n_rows, p=[0.32, 0.38, 0.3])

    vendor_reliability = np.clip(np.round(rng.normal(6.0, 2.0, size=n_rows)), 1, 10).astype(int)
    distance_km = np.clip(rng.gamma(shape=3.5, scale=110.0, size=n_rows), 20, 2200)

    base_lead_time: Dict[str, int] = {
        "Steel": 20,
        "Cement": 14,
        "Rebar": 18,
        "Transformer": 30,
        "HVAC": 26,
    }
    lead_time_promised = np.array(
        [max(4, int(rng.normal(base_lead_time[m], 4.0))) for m in material],
        dtype=int,
    )

    quantity_ranges: Dict[str, tuple[int, int]] = {
        "Steel": (40, 300),
        "Cement": (120, 800),
        "Rebar": (60, 450),
        "Transformer": (1, 25),
        "HVAC": (5, 80),
    }
    order_quantity = np.array(
        [rng.integers(quantity_ranges[m][0], quantity_ranges[m][1] + 1) for m in material],
        dtype=int,
    )

    slack_by_phase: Dict[str, int] = {"Foundation": 6, "Structure": 9, "Finishing": 5}
    schedule_slack = np.array(
        [max(1, int(rng.normal(slack_by_phase[p], 2.0))) for p in project_phase],
        dtype=int,
    )

    monsoon_flag = (season == "Monsoon").astype(float)
    short_lead_pressure = np.maximum(0.0, 18.0 - lead_time_promised) / 18.0
    large_order_pressure = order_quantity / np.maximum(1.0, np.percentile(order_quantity, 75))

    region_effect = pd.Series(region).map(
        {"North": 0.15, "South": 0.05, "East": 0.2, "West": 0.08, "Central": 0.12}
    ).to_numpy()
    material_effect = pd.Series(material).map(
        {"Steel": 0.15, "Cement": 0.08, "Rebar": 0.12, "Transformer": 0.25, "HVAC": 0.2}
    ).to_numpy()

    risk_score = (
        -2.6
        + 0.32 * (10 - vendor_reliability)
        + 0.0017 * distance_km
        + 1.05 * monsoon_flag
        + 1.15 * short_lead_pressure
        + 0.65 * large_order_pressure
        + region_effect
        + material_effect
        + rng.normal(0.0, 0.4, size=n_rows)
    )

    probability_late = _sigmoid(risk_score)
    is_late = rng.binomial(1, probability_late, size=n_rows)

    delay_mean = (
        0.35 * distance_km / 10.0
        + 1.1 * (10 - vendor_reliability)
        + 4.2 * monsoon_flag
        + 7.0 * short_lead_pressure
        + 2.8 * large_order_pressure
        + rng.normal(0.0, 2.2, size=n_rows)
    )
    delay_mean = np.clip(delay_mean, 0.0, 40.0)
    delay_noise = rng.normal(0.0, 3.5, size=n_rows)
    actual_delay = np.maximum(0.0, delay_mean + delay_noise)
    actual_delay = np.where(is_late == 1, actual_delay, 0.0)

    df = pd.DataFrame(
        {
            "Vendor_ID": vendor_ids,
            "Material_Type": material,
            "Order_Quantity": order_quantity,
            "Project_Phase": project_phase,
            "Region": region,
            "Vendor_Reliability_Score": vendor_reliability,
            "Distance_From_Supplier": np.round(distance_km, 2),
            "Lead_Time_Promised": lead_time_promised,
            "Season": season,
            "Schedule_Slack_Days": schedule_slack,
            "Actual_Delay_Days": np.round(actual_delay, 2),
        }
    )
    df["Is_Late"] = (df["Actual_Delay_Days"] > 0).astype(int)

    return df
