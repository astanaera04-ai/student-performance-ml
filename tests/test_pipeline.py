import numpy as np
import pytest
from sklearn.model_selection import cross_val_score

from student_ml.config import SCENARIOS
from student_ml.data import load_dataset, split_xy
from student_ml.evaluate import bootstrap_ci, classification_metrics
from student_ml.features import FeatureEngineer
from student_ml.models import build_pipeline, candidates
from student_ml.train import choose_threshold


@pytest.fixture(scope="module")
def xy():
    return split_xy(load_dataset())


def logistic():
    return next(c for c in candidates() if c.name == "Logistic regression")


def test_feature_engineer_adds_columns(xy):
    X, _ = xy
    out = FeatureEngineer().fit_transform(X)
    assert {"parent_edu", "alcohol", "social", "has_failures", "absence_rate_band"} <= set(out.columns)
    assert out["parent_edu"].between(0, 4).all()
    assert set(out["absence_rate_band"].unique()) <= {0, 1, 2, 3}
    assert "parent_edu" not in X.columns  # input is not modified in place


@pytest.mark.parametrize("scenario, should_see", [
    ("early", set()), ("after_g1", {"G1"}), ("after_g2", {"G1", "G2"}),
])
def test_scenarios_only_see_allowed_grades(xy, scenario, should_see):
    X, y = xy
    pipeline = build_pipeline(logistic(), SCENARIOS[scenario]).fit(X, y)
    names = set(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert {"G1", "G2"} & names == should_see
    assert "G3" not in names


def test_sensitive_column_is_not_used(xy):
    X, y = xy
    pipeline = build_pipeline(logistic(), SCENARIOS["early"]).fit(X, y)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    assert not any(name.startswith("sex") for name in names)


def test_early_model_beats_baseline(xy):
    X, y = xy
    auc = cross_val_score(build_pipeline(logistic(), SCENARIOS["early"]), X, y, cv=5, scoring="roc_auc")
    assert auc.mean() > 0.6


def test_grades_improve_the_model(xy):
    X, y = xy
    early = cross_val_score(build_pipeline(logistic(), SCENARIOS["early"]), X, y, cv=5, scoring="roc_auc")
    later = cross_val_score(build_pipeline(logistic(), SCENARIOS["after_g1"]), X, y, cv=5, scoring="roc_auc")
    assert later.mean() > early.mean() + 0.1


def test_choose_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    threshold = choose_threshold(y, proba, min_recall=0.8)
    recall = ((proba >= threshold) & (y == 1)).sum() / y.sum()
    assert recall >= 0.8


def test_metrics_and_ci_are_consistent():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    proba = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9, 0.6, 0.7])
    metrics = classification_metrics(y, proba, threshold=0.5)
    c = metrics["confusion"]
    assert c["tp"] + c["fn"] == y.sum()
    assert metrics["recall"] == pytest.approx(c["tp"] / (c["tp"] + c["fn"]), abs=1e-4)
    low, high = bootstrap_ci(y, proba, n=300)
    assert 0 <= low <= metrics["roc_auc"] <= high <= 1
