"""Feature engineering and the scikit-learn preprocessing pipeline.

The same functions are used for training and for prediction, so there is a single
source of truth for how raw applicant data becomes model input.
All transformations are stateless (or fitted on the training split only), which
avoids data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config

RATIO_CAPS = {"loan_to_income": 5.0, "loan_payment_to_income": 3.0, "obligations_to_income": 3.0}


def ensure_columns(X: pd.DataFrame) -> None:
    """Raise a clear error if required raw columns are missing."""
    missing = [c for c in config.RAW_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Coerce raw columns and derive affordability ratios and log amounts.

    Division by zero/negative income produces NaN (imputed later) instead of inf.
    """
    ensure_columns(X)
    X = X.copy()

    for col in config.RAW_NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

    for col in config.RAW_CATEGORICAL:
        s = X[col].astype("string").str.strip()
        s = s.mask(s == "", pd.NA)
        X[col] = s.astype(object).where(s.notna(), np.nan)

    income = X["annual_income"].where(X["annual_income"] > 0)
    monthly_income = income / 12.0
    term = X["loan_term_months"].where(X["loan_term_months"] > 0)
    loan = X["loan_amount"].where(X["loan_amount"] > 0)

    X["loan_to_income"] = loan / income
    X["loan_payment_to_income"] = (loan / term) / monthly_income
    X["obligations_to_income"] = X["monthly_obligations"].clip(lower=0) / monthly_income
    X["log_annual_income"] = np.log(income)
    X["log_loan_amount"] = np.log(loan)

    for col, cap in RATIO_CAPS.items():
        X[col] = X[col].replace([np.inf, -np.inf], np.nan).clip(upper=cap)
    for col in ("log_annual_income", "log_loan_amount"):
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
    return X


def build_preprocessor() -> ColumnTransformer:
    """Impute, scale numeric features and one-hot encode categorical features."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, config.MODEL_NUMERIC),
            ("cat", categorical, config.MODEL_CATEGORICAL),
        ],
        remainder="drop",
    )


def build_pipeline(estimator) -> Pipeline:
    """Full pipeline: raw applicant frame -> engineered features -> encoded -> model."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_engineered_features, validate=False)),
            ("prep", build_preprocessor()),
            ("clf", estimator),
        ]
    )


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Names of the columns produced by the preprocessing step."""
    return [str(n) for n in pipeline.named_steps["prep"].get_feature_names_out()]


def feature_group(transformed_name: str) -> str:
    """Map an encoded column name (e.g. ``cat__credit_history_Poor``) to its source feature."""
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__"):]
    body = transformed_name[len("cat__"):]
    for col in config.MODEL_CATEGORICAL:
        if body == col or body.startswith(col + "_"):
            return col
    return body
