"""Paths, column groups and modelling scenarios in one place."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
# Override with STUDENT_ML_MODELS when the package is installed outside the repo (e.g. in Docker).
MODELS_DIR = Path(os.getenv("STUDENT_ML_MODELS", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
PASS_MARK = 10  # Portuguese 0–20 scale: a final grade below 10 is a fail
TARGET = "at_risk"  # 1 = final grade G3 < 10

# --- raw columns, grouped by type (UCI "Student Performance" dataset) ---------
BINARY_COLS = [
    "school", "sex", "address", "famsize", "Pstatus", "schoolsup", "famsup",
    "paid", "activities", "nursery", "higher", "internet", "romantic",
]
NOMINAL_COLS = ["Mjob", "Fjob", "reason", "guardian"]
NUMERIC_COLS = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
GRADE_COLS = ["G1", "G2"]
# Not used by the production models: dropping it costs no accuracy and narrows the gap in how
# often girls and boys are flagged (see reports/analysis.json -> fairness_sex_early).
SENSITIVE_COLS = ("sex",)
ENGINEERED_COLS = ["parent_edu", "alcohol", "social", "has_failures", "absence_rate_band"]

ALLOWED_VALUES = {
    "school": {"GP", "MS"}, "sex": {"F", "M"}, "address": {"U", "R"},
    "famsize": {"LE3", "GT3"}, "Pstatus": {"T", "A"},
    "Mjob": {"teacher", "health", "services", "at_home", "other"},
    "Fjob": {"teacher", "health", "services", "at_home", "other"},
    "reason": {"home", "reputation", "course", "other"},
    "guardian": {"mother", "father", "other"},
    **{c: {"yes", "no"} for c in [
        "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]},
}
NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 4), "famrel": (1, 5), "freetime": (1, 5),
    "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}


@dataclass(frozen=True)
class Scenario:
    """When in the school year the prediction is made decides which grades we may use."""

    name: str
    description: str
    grade_cols: tuple[str, ...]

    @property
    def numeric_cols(self) -> list[str]:
        return NUMERIC_COLS + list(self.grade_cols) + ENGINEERED_COLS


SCENARIOS = {
    "early": Scenario("early", "Start of year: background and habits only, no grades", ()),
    "after_g1": Scenario("after_g1", "After the first period: + first-period grade G1", ("G1",)),
    "after_g2": Scenario("after_g2", "After the second period: + G1 and G2", ("G1", "G2")),
}
DEFAULT_SCENARIO = "early"
