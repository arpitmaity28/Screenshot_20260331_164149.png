"""Utility functions for model persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model(model: Any, path: str) -> None:
    """Save a model object to disk with joblib."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)


def load_model(path: str) -> Any:
    """Load a model object from disk with joblib."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(target)
