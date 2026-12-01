"""API tests use the trained models in models/ (committed, ~80 KB)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from student_ml.predict import predict_frame, risk_level

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_models_lists_all_scenarios():
    body = client.get("/models").json()
    assert [m["scenario"] for m in body] == ["early", "after_g1", "after_g2"]
    assert all(m["trained"] for m in body)


@pytest.mark.parametrize("scenario", ["early", "after_g1", "after_g2"])
def test_predict_returns_probability(student, scenario):
    response = client.post(f"/predict?scenario={scenario}", json=student)
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0 <= body["risk_probability"] <= 1
    assert body["scenario"] == scenario
    assert body["risk_level"] in {"low", "elevated", "high"}


def test_failing_grades_raise_risk(student):
    good = client.post("/predict?scenario=after_g2", json={**student, "G1": 15, "G2": 16}).json()
    bad = client.post("/predict?scenario=after_g2", json={**student, "G1": 5, "G2": 4}).json()
    assert bad["risk_probability"] > good["risk_probability"]
    assert bad["at_risk"] and not good["at_risk"]


def test_grade_required_for_later_scenarios(student):
    student.pop("G1")
    response = client.post("/predict?scenario=after_g1", json=student)
    assert response.status_code == 422
    assert "G1" in response.text


def test_invalid_input_is_rejected(student):
    assert client.post("/predict", json={**student, "age": 99}).status_code == 422
    assert client.post("/predict", json={**student, "Mjob": "astronaut"}).status_code == 422
    assert client.post("/predict?scenario=tomorrow", json=student).status_code == 422


def test_batch(student):
    response = client.post("/predict/batch", json={"students": [student, {**student, "failures": 3}]})
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_sex_does_not_change_prediction(student):
    """The production models do not use `sex`, so flipping it must not change the score."""
    f = client.post("/predict", json={**student, "sex": "F"}).json()["risk_probability"]
    m = client.post("/predict", json={**student, "sex": "M"}).json()["risk_probability"]
    assert f == m


def test_predict_frame_without_grades_for_early(student):
    frame = pd.DataFrame([{k: v for k, v in student.items() if k not in ("G1", "G2")}])
    assert len(predict_frame(frame, "early")) == 1


@pytest.mark.parametrize("p, expected", [(0.1, "low"), (0.5, "elevated"), (0.9, "high")])
def test_risk_level(p, expected):
    assert risk_level(p, threshold=0.4) == expected
