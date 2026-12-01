"""Train, tune and compare models for every scenario, then save the best one per scenario.

Protocol
1. Stratified 80/20 split. The test set is touched exactly once per scenario, at the very end.
2. For each candidate: randomized hyper-parameter search with 5-fold stratified CV (ROC-AUC).
3. The tuned candidates are compared with 5x3 repeated stratified CV on the training set.
4. The winner's decision threshold is chosen on out-of-fold training predictions so that it
   catches at least 80% of at-risk students (recall), with the best precision possible.
5. The winner is refit on the whole training set and evaluated on the untouched test set.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

from . import __version__
from .config import (
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SCENARIOS,
    TEST_SIZE,
    Scenario,
)
from .data import FEATURE_COLS, load_dataset, split_xy
from .evaluate import bootstrap_ci, classification_metrics
from .models import Candidate, build_pipeline, candidates

TARGET_RECALL = 0.80
CV_SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision", "balanced_accuracy": "balanced_accuracy"}


@dataclass
class TrainResult:
    scenario: str
    leaderboard: pd.DataFrame
    best_name: str
    threshold: float
    test_metrics: dict


def choose_threshold(y_true: np.ndarray, proba: np.ndarray, min_recall: float = TARGET_RECALL) -> float:
    """Highest-precision threshold that still reaches `min_recall` on the given predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = recall[:-1] >= min_recall  # the last point has no threshold
    if not ok.any():
        return 0.5
    best = np.argmax(np.where(ok, precision[:-1], -1))
    return float(thresholds[best])


def tune(candidate: Candidate, scenario: Scenario, X, y, n_iter: int) -> object:
    pipeline = build_pipeline(candidate, scenario)
    if not candidate.search_space or n_iter == 0:
        return pipeline
    search = RandomizedSearchCV(
        pipeline,
        candidate.search_space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search.best_estimator_


def train_scenario(scenario: Scenario, X_train, y_train, X_test, y_test, n_iter: int, repeats: int) -> TrainResult:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)
    rows, tuned = [], {}
    for candidate in candidates():
        start = time.perf_counter()
        model = tune(candidate, scenario, X_train, y_train, n_iter)
        scores = cross_validate(clone(model), X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        tuned[candidate.name] = model
        rows.append({
            "model": candidate.name,
            "roc_auc": scores["test_roc_auc"].mean(),
            "roc_auc_std": scores["test_roc_auc"].std(),
            "pr_auc": scores["test_average_precision"].mean(),
            "balanced_accuracy": scores["test_balanced_accuracy"].mean(),
            "seconds": round(time.perf_counter() - start, 1),
        })
        print(f"  {scenario.name:9s} {candidate.name:22s} ROC-AUC {rows[-1]['roc_auc']:.3f} "
              f"± {rows[-1]['roc_auc_std']:.3f}")

    leaderboard = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_name = leaderboard.loc[0, "model"]
    best = tuned[best_name]

    oof = cross_val_predict(
        clone(best), X_train, y_train, method="predict_proba",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    )[:, 1]
    threshold = choose_threshold(y_train.to_numpy(), oof)

    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test.to_numpy(), proba, threshold)
    metrics["roc_auc_95ci"] = bootstrap_ci(y_test.to_numpy(), proba)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": best,
            "threshold": threshold,
            "scenario": scenario.name,
            "scenario_description": scenario.description,
            "model_name": best_name,
            "feature_cols": FEATURE_COLS,
            "test_metrics": metrics,
            "version": __version__,
        },
        MODELS_DIR / f"{scenario.name}.joblib",
        compress=3,
    )
    return TrainResult(scenario.name, leaderboard, best_name, threshold, metrics)


def run(n_iter: int = 30, repeats: int = 3, scenarios: list[str] | None = None) -> dict[str, TrainResult]:
    df = load_dataset()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} students, test: {len(X_test)} students, "
          f"at-risk rate {y.mean():.1%}")

    results = {}
    for name in scenarios or list(SCENARIOS):
        results[name] = train_scenario(SCENARIOS[name], X_train, y_train, X_test, y_test, n_iter, repeats)

    REPORTS_DIR.mkdir(exist_ok=True)
    summary = {
        name: {
            "best_model": r.best_name,
            "threshold": round(r.threshold, 4),
            "test": r.test_metrics,
            "cv_leaderboard": r.leaderboard.round(4).to_dict(orient="records"),
        }
        for name, r in results.items()
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    return results
