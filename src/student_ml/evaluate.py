"""Metrics, uncertainty, interpretation and fairness checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import RANDOM_STATE


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, pred), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y_true: np.ndarray, proba: np.ndarray, n: int = 2000, alpha: float = 0.05) -> list[float]:
    """Percentile bootstrap confidence interval for ROC-AUC (the test set is small, so this matters)."""
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], proba[idx]))
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return [round(float(low), 4), round(float(high), 4)]


def raw_feature_importance(pipeline, X: pd.DataFrame, y: pd.Series, repeats: int = 30) -> pd.DataFrame:
    """Permutation importance on the *raw* input columns, so the result reads in plain terms."""
    result = permutation_importance(
        pipeline, X, y, scoring="roc_auc", n_repeats=repeats, random_state=RANDOM_STATE, n_jobs=-1
    )
    return (
        pd.DataFrame({"feature": X.columns, "importance": result.importances_mean, "std": result.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def subgroup_report(X: pd.DataFrame, y: pd.Series, proba: np.ndarray, threshold: float,
                    groups: tuple[str, ...] = ("sex", "school", "address")) -> pd.DataFrame:
    """Does the model miss at-risk students more often in some groups than in others?"""
    rows = []
    pred = (proba >= threshold).astype(int)
    for col in groups:
        for value in sorted(X[col].unique()):
            mask = (X[col] == value).to_numpy()
            yt, yp = y.to_numpy()[mask], pred[mask]
            rows.append({
                "group": f"{col}={value}",
                "students": int(mask.sum()),
                "at_risk": int(yt.sum()),
                "recall": round(recall_score(yt, yp, zero_division=0), 3) if yt.sum() else None,
                "flag_rate": round(float(yp.mean()), 3),
            })
    return pd.DataFrame(rows)
