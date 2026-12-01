"""Load a trained model and score students."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import joblib
import pandas as pd

from .config import DEFAULT_SCENARIO, MODELS_DIR, SCENARIOS
from .data import FEATURE_COLS, validate


class ModelNotTrainedError(FileNotFoundError):
    pass


@cache
def load_bundle(scenario: str = DEFAULT_SCENARIO, models_dir: str | Path = MODELS_DIR) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {list(SCENARIOS)}.")
    path = Path(models_dir) / f"{scenario}.joblib"
    if not path.exists():
        raise ModelNotTrainedError(f"{path} not found. Run `python -m student_ml train` first.")
    return joblib.load(path)


def risk_level(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.7):
        return "high"
    if probability >= threshold:
        return "elevated"
    return "low"


def predict_frame(students: pd.DataFrame, scenario: str = DEFAULT_SCENARIO) -> pd.DataFrame:
    """Return probability, flag and risk level for every row. G1/G2 may be absent for 'early'."""
    bundle = load_bundle(scenario)
    data = students.copy()
    for col in ("G1", "G2"):
        if col not in data.columns:
            if col in SCENARIOS[scenario].grade_cols:
                raise ValueError(f"Scenario {scenario!r} needs column {col}.")
            data[col] = 0  # ignored by the pipeline for this scenario
    validate(data, require_target=False)
    proba = bundle["pipeline"].predict_proba(data[FEATURE_COLS])[:, 1]
    threshold = bundle["threshold"]
    return pd.DataFrame(
        {
            "risk_probability": proba.round(4),
            "at_risk": proba >= threshold,
            "risk_level": [risk_level(p, threshold) for p in proba],
        },
        index=students.index,
    )
