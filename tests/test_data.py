import pandas as pd
import pytest

from student_ml.config import PASS_MARK
from student_ml.data import DataValidationError, add_target, load_dataset, validate


def test_dataset_loads_and_is_valid():
    df = load_dataset()
    assert df.shape[0] == 395 - 38  # students who missed the final exam are excluded
    assert df["missed_final_exam"].sum() == 0
    assert df["at_risk"].isin([0, 1]).all()
    assert df["at_risk"].mean() == pytest.approx((df["G3"] < PASS_MARK).mean())


def test_semicolon_separated_file_is_supported(tmp_path, raw_df):
    path = tmp_path / "semicolon.csv"
    raw_df.to_csv(path, sep=";", index=False)
    assert len(load_dataset(path, exclude_missed_exam=False)) == len(raw_df)


def test_target_boundary():
    df = add_target(pd.DataFrame({"G2": [9, 10, 0], "G3": [9, 10, 0]}))
    assert df["at_risk"].tolist() == [1, 0, 1]


def test_missed_final_exam_flag():
    df = add_target(pd.DataFrame({"G2": [11, 0, 8], "G3": [0, 0, 8]}))
    assert df["missed_final_exam"].tolist() == [1, 1, 0]


def test_missed_exam_students_explain_the_zero_absence_artifact(raw_df):
    full = load_dataset(exclude_missed_exam=False)
    missed = full[full["missed_final_exam"] == 1]
    assert len(missed) == 38
    assert (missed["absences"] == 0).all()


def test_missing_column_is_reported(raw_df):
    with pytest.raises(DataValidationError, match="absences"):
        validate(raw_df.drop(columns=["absences"]))


def test_bad_category_is_reported(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "Mjob"] = "astronaut"
    with pytest.raises(DataValidationError, match="Mjob"):
        validate(bad)


def test_out_of_range_number_is_reported(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "age"] = 40
    with pytest.raises(DataValidationError, match="age"):
        validate(bad)


def test_target_not_required_for_prediction(raw_df):
    validate(raw_df.drop(columns=["G3"]), require_target=False)
