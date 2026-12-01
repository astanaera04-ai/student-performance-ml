import pandas as pd
import pytest

from student_ml.config import DATA_PATH


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture
def student() -> dict:
    """A typical student, as the API receives it."""
    return {
        "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
        "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
        "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
        "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
        "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 3, "absences": 4,
        "G1": 12, "G2": 12,
    }
