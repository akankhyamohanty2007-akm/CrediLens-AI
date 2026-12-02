"""Bundle persistence, applicant validation and prediction."""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import config
from src.data_loader import SYNTHETIC_INFO, generate_synthetic_dataset
from src.model_training import train_and_evaluate

log = logging.getLogger(__name__)

REQUIRED_BUNDLE_KEYS = {"pipeline", "model_name", "comparison", "test_probs", "y_test", "categories", "background"}


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_bundle(bundle: dict, path=config.MODEL_PATH, info_path=config.MODEL_INFO_PATH) -> bool:
    """Save the model bundle. Returns False (without raising) if the folder is read-only."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path, compress=3)
        info = {
            "model_name": bundle["model_name"],
            "trained_at": bundle["trained_at"],
            "versions": bundle["versions"],
            "dataset": bundle["dataset_info"].get("name"),
            "is_synthetic": bundle["dataset_info"].get("is_synthetic"),
        }
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("Could not save model: %s", exc)
        return False


def load_bundle(path=config.MODEL_PATH) -> dict | None:
    """Load a saved bundle; return None if missing, corrupt or built with another scikit-learn."""
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or not REQUIRED_BUNDLE_KEYS.issubset(bundle):
            return None
        saved = bundle.get("versions", {}).get("sklearn", "")
        if saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            log.warning("Saved model uses scikit-learn %s but %s is installed.", saved, sklearn.__version__)
            return None
        return bundle
    except Exception as exc:  # noqa: BLE001 - any unpickling problem means "retrain"
        log.warning("Could not load model: %s", exc)
        return None


def train_demo_bundle(n_rows: int = config.DEMO_ROWS) -> dict:
    return train_and_evaluate(generate_synthetic_dataset(n_rows), SYNTHETIC_INFO)


def load_or_train_default(force_retrain: bool = False) -> dict:
    """Return the saved demo model, training (and saving) a new one if it is unavailable."""
    if not force_retrain:
        bundle = load_bundle()
        if bundle is not None:
            return bundle
    bundle = train_demo_bundle()
    save_bundle(bundle)
    return bundle


# --------------------------------------------------------------------------- #
# Applicant handling
# --------------------------------------------------------------------------- #
def applicant_to_frame(inputs: dict) -> pd.DataFrame:
    """One-row frame in the exact raw schema used for training."""
    return pd.DataFrame([{c: inputs.get(c) for c in config.RAW_FEATURES}])


def validate_applicant(inputs: dict, categories: dict | None = None) -> list[str]:
    """Return a list of human-readable problems (empty list means the input is valid)."""
    errors: list[str] = []
    categories = categories or config.DEFAULT_CATEGORIES

    for col in config.RAW_NUMERIC:
        value = inputs.get(col)
        label = config.FEATURE_LABELS[col]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            errors.append(f"{label} is required.")
            continue
        lo, hi = config.VALID_RANGES[col]
        if not (lo <= float(value) <= hi):
            errors.append(f"{label} must be between {lo:,} and {hi:,}.")
    for col in config.RAW_CATEGORICAL:
        if inputs.get(col) not in categories.get(col, []):
            errors.append(f"{config.FEATURE_LABELS[col]} must be one of: {', '.join(categories.get(col, []))}.")
    if errors:
        return errors

    age, years = float(inputs["age"]), float(inputs["employment_years"])
    if years > age - 14:
        errors.append("Employment duration is not consistent with the applicant's age.")
    income = float(inputs["annual_income"])
    if float(inputs["monthly_obligations"]) > income / 12:
        errors.append("Monthly obligations cannot exceed the applicant's monthly income.")
    if float(inputs["loan_amount"]) > income * 20:
        errors.append("Loan amount is more than 20 times annual income; please check the figures.")
    return errors


def classify_risk(probability: float, low_threshold: float, high_threshold: float) -> str:
    """Map a default probability to Low / Moderate / High risk using configurable thresholds."""
    if low_threshold >= high_threshold:
        raise ValueError("The low-risk threshold must be below the high-risk threshold.")
    if probability >= high_threshold:
        return config.RISK_HIGH
    if probability >= low_threshold:
        return config.RISK_MODERATE
    return config.RISK_LOW


def predict_proba(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(frame)[:, 1]


def assess(bundle: dict, inputs: dict, low_threshold: float, high_threshold: float) -> dict:
    """Predict default probability and risk category for one applicant."""
    prob = float(predict_proba(bundle, applicant_to_frame(inputs))[0])
    return {
        "probability": prob,
        "category": classify_risk(prob, low_threshold, high_threshold),
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
    }
