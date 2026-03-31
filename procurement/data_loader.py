"""Data loading utilities for procurement delay analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import pandas as pd

from synthetic_generator import generate_synthetic_procurement_data


EXPECTED_COLUMNS = [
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
    "Actual_Delay_Days",
    "Is_Late",
]


def validate_schema(df: pd.DataFrame) -> None:
    """Validate that input data contains all expected columns."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_data(
    source: Literal["synthetic", "csv"] = "synthetic",
    csv_path: Optional[str] = None,
    n_rows: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load procurement data from synthetic generator or CSV file."""
    if source == "synthetic":
        df = generate_synthetic_procurement_data(n_rows=n_rows, random_state=random_state)
        validate_schema(df)
        return df[EXPECTED_COLUMNS].copy()

    if source == "csv":
        if not csv_path:
            raise ValueError("csv_path is required when source='csv'.")

        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(path)
        validate_schema(df)
        return df[EXPECTED_COLUMNS].copy()

    raise ValueError("source must be either 'synthetic' or 'csv'.")
