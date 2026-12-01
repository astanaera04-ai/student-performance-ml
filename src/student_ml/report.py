"""Build figures and tables for the README from the saved models and metrics."""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from .config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, SCENARIOS, TEST_SIZE  # noqa: E402
from .data import load_dataset, split_xy  # noqa: E402
from .evaluate import raw_feature_importance, subgroup_report  # noqa: E402
from .features import make_preprocessor  # noqa: E402

# Validated categorical palette, fixed order: one colour per scenario, never cycled.
SCENARIO_COLORS = {"early": "#257de0", "after_g1": "#f47230", "after_g2": "#00b894"}
SCENARIO_LABELS = {
    "early": "Start of year",
    "after_g1": "After 1st period (G1)",
    "after_g2": "After 2nd period (G1+G2)",
}
FEATURE_LABELS = {
    "failures": "Past class failures", "absences": "Absences", "goout": "Going out with friends",
    "Mjob": "Mother's job", "Fjob": "Father's job", "famsup": "Family help with studies",
    "schoolsup": "Extra school support", "famrel": "Family relationships", "reason": "Reason for school choice",
    "Walc": "Weekend alcohol", "Dalc": "Workday alcohol", "age": "Age", "freetime": "Free time",
    "studytime": "Weekly study time", "higher": "Wants higher education", "Medu": "Mother's education",
    "Fedu": "Father's education", "health": "Health", "paid": "Paid extra classes", "romantic": "In a relationship",
    "internet": "Internet at home", "guardian": "Guardian", "address": "Urban / rural", "school": "School",
    "traveltime": "Travel time", "activities": "Extra-curricular", "nursery": "Attended nursery",
    "famsize": "Family size", "Pstatus": "Parents together", "sex": "Sex", "G1": "Grade G1", "G2": "Grade G2",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def _split():
    X, y = split_xy(load_dataset())
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def model_comparison(metrics: dict) -> None:
    models = [row["model"] for row in metrics["early"]["cv_leaderboard"]]
    models = sorted(models, key=lambda m: m.startswith("Baseline"))  # baseline last
    fig, ax = plt.subplots(figsize=(7.5, 4))
    height = 0.26
    y = np.arange(len(models))
    for i, name in enumerate(SCENARIOS):
        board = {r["model"]: r for r in metrics[name]["cv_leaderboard"]}
        means = [board[m]["roc_auc"] for m in models]
        stds = [board[m]["roc_auc_std"] for m in models]
        ax.barh(y + (i - 1) * height, means, height=height - 0.03, xerr=stds, color=SCENARIO_COLORS[name],
                error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2}, label=SCENARIO_LABELS[name])
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("ROC-AUC, 5×3 repeated cross-validation (mean ± std)")
    ax.set_title("Model comparison: grades matter far more than any algorithm choice", loc="left")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png")
    plt.close(fig)


def roc_curves(bundles: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for name, bundle in bundles.items():
        proba = bundle["pipeline"].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = bundle["test_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, lw=2, color=SCENARIO_COLORS[name],
                label=f"{SCENARIO_LABELS[name]}: {auc:.2f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (at-risk students caught)")
    ax.set_title("ROC on the held-out test set (79 students)", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9, title="Scenario: ROC-AUC", title_fontsize=9)
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_test.png")
    plt.close(fig)


def importance_chart(importance: pd.DataFrame, top: int = 12) -> None:
    data = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = [FEATURE_LABELS.get(f, f) for f in data["feature"]]
    ax.barh(labels, data["importance"], xerr=data["std"], color=SCENARIO_COLORS["early"], height=0.6,
            error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("What the start-of-year model relies on", loc="left")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance_early.png")
    plt.close(fig)


def fairness_experiment(early_bundle: dict, X_train, y_train, X_test, y_test) -> dict:
    """Compare the production start-of-year model (no `sex`) with the same model given `sex`."""
    from sklearn.base import clone
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, cross_val_score

    from .train import choose_threshold

    pipeline = early_bundle["pipeline"]  # production model: does not see `sex`
    with_sex = clone(pipeline)
    with_sex.set_params(preprocess=make_preprocessor(
        SCENARIOS["early"], scale=pipeline.named_steps["preprocess"].transformers[2][1] != "passthrough",
        drop=()))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    rows = {}
    for label, model in (("with sex", with_sex), ("without sex (production)", clone(pipeline))):
        auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        oof = cross_val_predict(clone(model), X_train, y_train, method="predict_proba",
                                cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))[:, 1]
        threshold = choose_threshold(y_train.to_numpy(), oof)
        model.fit(X_train, y_train)
        flags = model.predict_proba(X_test)[:, 1] >= threshold
        rows[label] = {
            "cv_roc_auc": round(float(auc.mean()), 4),
            "cv_roc_auc_std": round(float(auc.std()), 4),
            "flag_rate_F": round(float(flags[(X_test["sex"] == "F").to_numpy()].mean()), 3),
            "flag_rate_M": round(float(flags[(X_test["sex"] == "M").to_numpy()].mean()), 3),
        }
    return rows


def top_k_capture(y_true: np.ndarray, proba: np.ndarray, shares=(0.2, 0.3, 0.4, 0.5)) -> list[dict]:
    """If a school can only help the k% highest-risk students, how many at-risk students does it reach?"""
    order = np.argsort(-proba)
    rows = []
    for share in shares:
        n = int(round(share * len(y_true)))
        hit = y_true[order[:n]]
        rows.append({"share": share, "caught": round(float(hit.sum() / y_true.sum()), 3),
                     "precision": round(float(hit.mean()), 3)})
    return rows


def run() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    bundles = {name: joblib.load(MODELS_DIR / f"{name}.joblib") for name in SCENARIOS}
    X_train, X_test, y_train, y_test = _split()

    model_comparison(metrics)
    roc_curves(bundles, X_test, y_test)

    early = bundles["early"]
    # Importance on the training set (316 rows) is far more stable than on the 79-row test set.
    importance = raw_feature_importance(early["pipeline"], X_train, y_train)
    importance_chart(importance)

    proba_test = early["pipeline"].predict_proba(X_test)[:, 1]
    groups = subgroup_report(X_test, y_test, proba_test, early["threshold"])

    # Sanity check for the data artifact: with missed-exam students excluded, students with
    # 0 absences should no longer look riskier than students with a few absences.
    probe = X_train.copy()
    zero_vs_some = {}
    for absences in (0, 4):
        probe["absences"] = absences
        zero_vs_some[f"mean_risk_absences_{absences}"] = round(
            float(early["pipeline"].predict_proba(probe)[:, 1].mean()), 4)

    fairness = fairness_experiment(early, X_train, y_train, X_test, y_test)
    capture = {name: top_k_capture(y_test.to_numpy(), b["pipeline"].predict_proba(X_test)[:, 1])
               for name, b in bundles.items()}

    extra = {
        "fairness_sex_early": fairness,
        "top_k_capture_test": capture,
        "importance_top": importance.head(8).round(4).to_dict(orient="records"),
        "subgroups_early_test": groups.to_dict(orient="records"),
        "absence_artifact_check": zero_vs_some,
    }
    (REPORTS_DIR / "analysis.json").write_text(json.dumps(extra, indent=2))
    return extra
