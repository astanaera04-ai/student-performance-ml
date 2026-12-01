"""Candidate models and their hyper-parameter search spaces."""
from dataclasses import dataclass, field

from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import RANDOM_STATE, SENSITIVE_COLS, Scenario
from .features import FeatureEngineer, make_preprocessor


@dataclass
class Candidate:
    name: str
    estimator: object
    scale: bool = True
    search_space: dict = field(default_factory=dict)


def candidates() -> list[Candidate]:
    return [
        Candidate("Baseline (majority)", DummyClassifier(strategy="prior"), scale=False),
        Candidate(
            "Logistic regression",
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            search_space={"model__C": loguniform(1e-3, 10)},
        ),
        Candidate(
            "SVM (RBF)",
            # SVC has no native probabilities; sigmoid calibration on internal CV provides them.
            CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"), method="sigmoid", ensemble=False),
            search_space={
                "model__estimator__C": loguniform(1e-2, 100),
                "model__estimator__gamma": loguniform(1e-4, 1e-1),
            },
        ),
        Candidate(
            "Random forest",
            RandomForestClassifier(
                n_estimators=400, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
            ),
            scale=False,
            search_space={
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": randint(1, 15),
                "model__max_features": uniform(0.2, 0.6),
            },
        ),
        Candidate(
            "Gradient boosting",
            HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            scale=False,
            search_space={
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_depth": [2, 3, 4, None],
                "model__max_iter": randint(50, 400),
                "model__min_samples_leaf": randint(5, 40),
                "model__l2_regularization": loguniform(1e-3, 10),
            },
        ),
    ]


def build_pipeline(candidate: Candidate, scenario: Scenario, drop: tuple[str, ...] = SENSITIVE_COLS) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", FeatureEngineer()),
            ("preprocess", make_preprocessor(scenario, scale=candidate.scale, drop=drop)),
            ("model", candidate.estimator),
        ]
    )
