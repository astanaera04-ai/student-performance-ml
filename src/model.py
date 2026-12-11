"""Features and models.

Two moments in the school year:
- early:    start of the year, only background and habits are known
- after_g1: after the first period, the first-period grade G1 is known too
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = [
    "school", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
]
NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
# `sex` is not used: it adds no accuracy and could make the model treat girls and boys differently.
# G2 and G3 are never used: G3 is what we predict and G2 comes too late to help.

SCENARIOS = {
    "early": NUMERIC,
    "after_g1": NUMERIC + ["G1"],
}

MODELS = {
    "Logistic regression": LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42
    ),
    "Gradient boosting": HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=42
    ),
}


def make_pipeline(model, scenario="early"):
    """One-hot encode categories, scale numbers, then fit the model. All in one Pipeline,
    so cross-validation never leaks information from the test folds."""
    preprocess = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
            ("numeric", StandardScaler(), SCENARIOS[scenario]),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def feature_columns():
    """Every column the pipelines may read (each scenario keeps only what it is allowed to see)."""
    return CATEGORICAL + NUMERIC + ["G1"]
