"""Demo runner for the Procurement Lead-Time Risk & Delay Propagation Engine."""

from __future__ import annotations

import json

from data_loader import load_data
from procurement_engine import evaluate_procurement, get_or_train_models


def main() -> None:
    """Run an end-to-end demonstration of the procurement risk engine."""
    dataset = load_data(source="synthetic", n_rows=4000, random_state=42)
    get_or_train_models(dataset)

    sample_order = {
        "Vendor_ID": "V017",
        "Material_Type": "Steel",
        "Order_Quantity": 260,
        "Project_Phase": "Structure",
        "Region": "East",
        "Vendor_Reliability_Score": 3,
        "Distance_From_Supplier": 980.0,
        "Lead_Time_Promised": 10,
        "Season": "Monsoon",
        "Schedule_Slack_Days": 4,
    }

    report = evaluate_procurement(order_input=sample_order, mode="synthetic")

    print("=== Procurement Lead-Time Risk Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
