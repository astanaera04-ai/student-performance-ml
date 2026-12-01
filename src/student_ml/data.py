"""Loading, validation and target creation."""
from pathlib import Path

import pandas as pd

from .config import (
    ALLOWED_VALUES,
    BINARY_COLS,
    DATA_PATH,
    GRADE_COLS,
    NOMINAL_COLS,
    NUMERIC_COLS,
    NUMERIC_RANGES,
    PASS_MARK,
    TARGET,
)

FEATURE_COLS = BINARY_COLS + NOMINAL_COLS + NUMERIC_COLS + GRADE_COLS


class DataValidationError(ValueError):
    """Raised when input data does not match the expected schema."""


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Check columns, missing values, categories and numeric ranges. Returns the same frame."""
    required = FEATURE_COLS + (["G3"] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")

    problems: list[str] = []
    nulls = df[required].isna().sum()
    problems += [f"{col}: {n} missing values" for col, n in nulls.items() if n]

    for col, allowed in ALLOWED_VALUES.items():
        bad = set(df[col].dropna().unique()) - allowed
        if bad:
            problems.append(f"{col}: unexpected values {sorted(map(str, bad))}")

    for col, (low, high) in NUMERIC_RANGES.items():
        if col not in df.columns or (col == "G3" and not require_target):
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            problems.append(f"{col}: non-numeric values")
        elif ((values < low) | (values > high)).any():
            problems.append(f"{col}: values outside [{low}, {high}]")

    if problems:
        raise DataValidationError("Invalid data:\n- " + "\n- ".join(problems))
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """at_risk = 1 when the final grade is below the pass mark."""
    out = df.copy()
    out[TARGET] = (out["G3"] < PASS_MARK).astype(int)
    # 38 students have a final grade of exactly 0 and *all* of them have 0 recorded absences:
    # they did not sit the final exam (13 already had G2 = 0, i.e. left earlier). Their absences were
    # simply not recorded, so "0 absences" looks risky to a model trained on them — a spurious pattern.
    out["missed_final_exam"] = (out["G3"] == 0).astype(int)
    return out


def load_dataset(path: str | Path = DATA_PATH, exclude_missed_exam: bool = True) -> pd.DataFrame:
    """Load, validate and add the target.

    By default students who did not sit the final exam are excluded: the model predicts failing
    the exam among students who take it. Dropping out is a different problem that needs data
    this dataset does not have (their absences were not recorded).
    """
    df = pd.read_csv(path, sep=None, engine="python")  # works for both "," and ";" separated files
    validate(df)
    df = add_target(df)
    if exclude_missed_exam:
        df = df[df["missed_final_exam"] == 0].reset_index(drop=True)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURE_COLS].copy(), df[TARGET].copy()
