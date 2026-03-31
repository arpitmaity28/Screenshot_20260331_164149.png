"""Monte Carlo delay propagation simulation."""

from __future__ import annotations

from typing import Dict

import numpy as np


def simulate_delay_propagation(
    predicted_delay_days: float,
    schedule_slack_days: float,
    n_runs: int = 1000,
    random_state: int = 42,
) -> Dict[str, float | str]:
    """Simulate propagated project delay from procurement lead-time uncertainty."""
    rng = np.random.default_rng(random_state)

    mean_delay = max(0.0, float(predicted_delay_days))
    slack = max(0.0, float(schedule_slack_days))

    sigma = max(1.0, 0.35 * mean_delay + 0.8)
    sampled_delay = rng.normal(loc=mean_delay, scale=sigma, size=n_runs)
    sampled_delay = np.clip(sampled_delay, 0.0, None)

    propagated_delay = np.maximum(0.0, sampled_delay - slack)

    expected_project_delay = float(np.mean(propagated_delay))
    p90_delay = float(np.percentile(propagated_delay, 90))

    if expected_project_delay < 2.0:
        risk_level = "Low"
    elif expected_project_delay <= 5.0:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "expected_project_delay": expected_project_delay,
        "p90_delay": p90_delay,
        "risk_level": risk_level,
    }
