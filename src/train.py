"""Compare three models with cross-validation, keep the best one for each scenario,
evaluate it once on a held-out test set and save it.

Run:  python src/train.py
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402

from data import ROOT, load_data  # noqa: E402
from model import MODELS, SCENARIOS, feature_columns, make_pipeline  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LABELS = {"early": "Start of year", "after_g1": "After 1st period (G1)"}
COLORS = {"early": "#257de0", "after_g1": "#f47230"}


def main():
    df = load_data()
    X, y = df[feature_columns()], df["at_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"{len(df)} students ({y.mean():.0%} at risk): {len(X_train)} for training, {len(X_test)} for testing\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fig, ax = plt.subplots(figsize=(5, 4.6))

    for scenario in SCENARIOS:
        # 1. Compare the models with 5-fold cross-validation on the training set only.
        scores = {}
        for name, model in MODELS.items():
            auc = cross_val_score(make_pipeline(clone(model), scenario), X_train, y_train, cv=cv, scoring="roc_auc")
            scores[name] = (round(auc.mean(), 3), round(auc.std(), 3))
            print(f"{LABELS[scenario]:22s} {name:20s} ROC-AUC {auc.mean():.3f} ± {auc.std():.3f}")
        best = max(scores, key=lambda n: scores[n][0])

        # 2. Train the best model on all training data and test it once on unseen students.
        pipeline = make_pipeline(clone(MODELS[best]), scenario).fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        test = {
            "roc_auc": round(roc_auc_score(y_test, proba), 3),
            "recall": round(recall_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred), 3),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        print(f"  -> best: {best}; test ROC-AUC {test['roc_auc']}, recall {test['recall']}, "
              f"precision {test['precision']}\n")

        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump({"pipeline": pipeline, "model_name": best, "test": test}, MODELS_DIR / f"{scenario}.joblib")
        results[scenario] = {"best_model": best, "cv_roc_auc": scores, "test": test}

        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, lw=2, color=COLORS[scenario], label=f"{LABELS[scenario]}: {test['roc_auc']:.2f}")

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    ax.plot([0, 1], [0, 1], color="#666666", lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("At-risk students caught (true positive rate)")
    ax.set_title(f"ROC on the test set ({len(X_test)} students)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", title="ROC-AUC")
    ax.grid(True, color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_test.png", dpi=150)
    print(f"Saved models to {MODELS_DIR.name}/ and results to {REPORTS_DIR.name}/")


if __name__ == "__main__":
    main()
