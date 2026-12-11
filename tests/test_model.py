from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score

from data import load_data
from model import MODELS, feature_columns, make_pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def xy():
    df = load_data()
    return df[feature_columns()], df["at_risk"]


@pytest.mark.parametrize("scenario, sees_g1", [("early", False), ("after_g1", True)])
def test_each_scenario_only_sees_allowed_columns(xy, scenario, sees_g1):
    X, y = xy
    pipeline = make_pipeline(MODELS["Logistic regression"], scenario).fit(X, y)
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert any("G1" in n for n in names) == sees_g1
    assert not any(n.split("__")[1].startswith(("G2", "G3", "sex")) for n in names)


def test_knowing_g1_improves_the_model(xy):
    X, y = xy
    early = cross_val_score(make_pipeline(MODELS["Logistic regression"], "early"), X, y, cv=5, scoring="roc_auc")
    later = cross_val_score(make_pipeline(MODELS["Logistic regression"], "after_g1"), X, y, cv=5, scoring="roc_auc")
    assert early.mean() > 0.6
    assert later.mean() > early.mean() + 0.1


def test_saved_models_predict(xy):
    X, _ = xy
    for scenario in ("early", "after_g1"):
        bundle = joblib.load(ROOT / "models" / f"{scenario}.joblib")
        proba = bundle["pipeline"].predict_proba(X.head(5))[:, 1]
        assert ((proba >= 0) & (proba <= 1)).all()


def test_low_g1_means_higher_risk(xy):
    X, _ = xy
    pipeline = joblib.load(ROOT / "models" / "after_g1.joblib")["pipeline"]
    student = X.iloc[[0]].copy()
    good, bad = student.assign(G1=16), student.assign(G1=5)
    risk = pipeline.predict_proba(pd.concat([good, bad]))[:, 1]
    assert risk[1] > risk[0]
