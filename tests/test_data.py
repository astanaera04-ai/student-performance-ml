from data import load_data


def test_students_who_missed_the_exam_are_dropped():
    full = load_data(drop_missed_exam=False)
    clean = load_data()
    assert len(full) == 395
    assert len(clean) == 395 - 38
    assert (clean["G3"] > 0).all()


def test_missed_exam_students_all_have_zero_absences():
    """This is why they are dropped: their absences were never recorded."""
    full = load_data(drop_missed_exam=False)
    missed = full[full["G3"] == 0]
    assert len(missed) == 38
    assert (missed["absences"] == 0).all()


def test_target():
    df = load_data()
    assert set(df["at_risk"].unique()) == {0, 1}
    assert (df.loc[df["G3"] < 10, "at_risk"] == 1).all()
    assert (df.loc[df["G3"] >= 10, "at_risk"] == 0).all()
