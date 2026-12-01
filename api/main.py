"""REST API that serves the at-risk models.

Run:  uvicorn api.main:app --reload     Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from student_ml import __version__
from student_ml.config import SCENARIOS
from student_ml.predict import ModelNotTrainedError, load_bundle, predict_frame

YesNo = Literal["yes", "no"]
Job = Literal["teacher", "health", "services", "at_home", "other"]
ScenarioName = Literal["early", "after_g1", "after_g2"]
ScenarioQuery = Annotated[ScenarioName, Query(description="When in the school year the prediction is made")]


class Student(BaseModel):
    school: Literal["GP", "MS"] = "GP"
    sex: Literal["F", "M"]
    age: int = Field(ge=15, le=22)
    address: Literal["U", "R"] = "U"
    famsize: Literal["LE3", "GT3"] = "GT3"
    Pstatus: Literal["T", "A"] = "T"
    Medu: int = Field(ge=0, le=4, description="Mother's education, 0 none … 4 higher")
    Fedu: int = Field(ge=0, le=4, description="Father's education, 0 none … 4 higher")
    Mjob: Job = "other"
    Fjob: Job = "other"
    reason: Literal["home", "reputation", "course", "other"] = "course"
    guardian: Literal["mother", "father", "other"] = "mother"
    traveltime: int = Field(1, ge=1, le=4)
    studytime: int = Field(ge=1, le=4, description="1: <2h … 4: >10h per week")
    failures: int = Field(ge=0, le=4, description="Past class failures (4 means 4 or more)")
    schoolsup: YesNo = "no"
    famsup: YesNo = "no"
    paid: YesNo = "no"
    activities: YesNo = "no"
    nursery: YesNo = "yes"
    higher: YesNo = "yes"
    internet: YesNo = "yes"
    romantic: YesNo = "no"
    famrel: int = Field(4, ge=1, le=5)
    freetime: int = Field(3, ge=1, le=5)
    goout: int = Field(3, ge=1, le=5)
    Dalc: int = Field(1, ge=1, le=5)
    Walc: int = Field(1, ge=1, le=5)
    health: int = Field(3, ge=1, le=5)
    absences: int = Field(ge=0, le=93)
    G1: int | None = Field(None, ge=0, le=20, description="First-period grade (needed after_g1, after_g2)")
    G2: int | None = Field(None, ge=0, le=20, description="Second-period grade (needed after_g2)")

    model_config = {
        "json_schema_extra": {
            "examples": [{"sex": "F", "age": 17, "Medu": 2, "Fedu": 2, "studytime": 2, "failures": 1,
                          "absences": 10, "goout": 4, "G1": 9}]
        }
    }


class Prediction(BaseModel):
    risk_probability: float
    at_risk: bool
    risk_level: Literal["low", "elevated", "high"]
    scenario: ScenarioName
    model: str


class BatchRequest(BaseModel):
    students: list[Student] = Field(min_length=1, max_length=1000)


app = FastAPI(
    title="Student at-risk API",
    version=__version__,
    description="Predicts whether a student is at risk of failing the final maths exam (grade < 10/20).",
)


def _score(students: list[Student], scenario: str) -> list[Prediction]:
    needed = SCENARIOS[scenario].grade_cols
    for i, s in enumerate(students):
        missing = [g for g in needed if getattr(s, g) is None]
        if missing:
            raise HTTPException(422, f"Student {i}: scenario '{scenario}' needs {', '.join(missing)}.")
    try:
        bundle = load_bundle(scenario)
    except ModelNotTrainedError as error:
        raise HTTPException(503, str(error)) from error
    frame = pd.DataFrame([s.model_dump() for s in students]).fillna(0)
    result = predict_frame(frame, scenario)
    return [
        Prediction(risk_probability=float(r.risk_probability), at_risk=bool(r.at_risk),
                   risk_level=r.risk_level, scenario=scenario, model=bundle["model_name"])
        for r in result.itertuples()
    ]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/models")
def models() -> list[dict]:
    """Which scenarios exist, which model won and how it scored on the held-out test set."""
    out = []
    for name, scenario in SCENARIOS.items():
        try:
            bundle = load_bundle(name)
        except ModelNotTrainedError:
            out.append({"scenario": name, "trained": False})
            continue
        out.append({
            "scenario": name,
            "description": scenario.description,
            "trained": True,
            "model": bundle["model_name"],
            "threshold": round(bundle["threshold"], 4),
            "test_metrics": bundle["test_metrics"],
        })
    return out


@app.post("/predict", response_model=Prediction)
def predict(student: Student, scenario: ScenarioQuery = "early") -> Prediction:
    return _score([student], scenario)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(request: BatchRequest, scenario: ScenarioQuery = "early") -> list[Prediction]:
    return _score(request.students, scenario)
