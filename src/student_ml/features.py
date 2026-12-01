"""Feature engineering and preprocessing as scikit-learn components.

Everything lives inside the pipeline, so the exact same transformations are applied during
cross-validation, training and in the API — no train/serve skew and no leakage between folds.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BINARY_COLS, NOMINAL_COLS, Scenario


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain features built from the raw columns.

    - parent_edu: highest education level of either parent (0–4)
    - alcohol: weighted weekly alcohol use (5 workdays + 2 weekend days)
    - social: free time and going out combined
    - has_failures: any past class failure (the strongest single signal in EDA)
    - absence_rate_band: absences grouped into 0 / 1–5 / 6–15 / 16+
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["parent_edu"] = X[["Medu", "Fedu"]].max(axis=1)
        X["alcohol"] = (5 * X["Dalc"] + 2 * X["Walc"]) / 7
        X["social"] = (X["freetime"] + X["goout"]) / 2
        X["has_failures"] = (X["failures"] > 0).astype(int)
        X["absence_rate_band"] = np.digitize(X["absences"], bins=[1, 6, 16])
        return X


def make_preprocessor(scenario: Scenario, scale: bool = True, drop: tuple[str, ...] = ()) -> ColumnTransformer:
    """One-hot encode categoricals, scale numbers (for linear models), drop columns not allowed.

    `drop` removes extra input columns, e.g. ("sex",) for the fairness experiment.
    """
    def keep(cols: list[str]) -> list[str]:
        return [c for c in cols if c not in drop]

    return ColumnTransformer(
        transformers=[
            ("binary", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), keep(BINARY_COLS)),
            ("nominal", OneHotEncoder(handle_unknown="ignore"), keep(NOMINAL_COLS)),
            ("numeric", StandardScaler() if scale else "passthrough", keep(scenario.numeric_cols)),
        ],
        remainder="drop",  # grades that the scenario is not allowed to see are dropped here
        verbose_feature_names_out=False,
    )
