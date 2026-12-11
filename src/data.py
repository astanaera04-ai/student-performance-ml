"""Load and clean the student data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student-mat.csv"
PASS_MARK = 10  # Portuguese 0–20 scale: a final grade below 10 is a fail


def load_data(path=DATA_PATH, drop_missed_exam=True):
    """Load the dataset and add the target column `at_risk` (1 = final grade below 10).

    38 students have a final grade of exactly 0, and all of them have 0 recorded absences.
    They did not sit the final exam, and their absences were never recorded. If we keep them,
    the model learns a false rule: "0 absences means risk". So we drop them by default.
    """
    df = pd.read_csv(path, sep=None, engine="python")  # works with "," or ";" separators
    if drop_missed_exam:
        df = df[df["G3"] > 0].reset_index(drop=True)
    df["at_risk"] = (df["G3"] < PASS_MARK).astype(int)
    return df
