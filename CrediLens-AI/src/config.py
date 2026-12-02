"""Central configuration: paths, feature schema, thresholds and labels.

Everything that other modules need to agree on (column names, valid ranges,
default thresholds) lives here, so training and prediction can never drift apart.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Branding
# --------------------------------------------------------------------------- #
APP_NAME = "CrediLens AI"
APP_TAGLINE = "Explainable Credit Risk Assessment Using Interpretable ML"
FOOTER_TEXT = "Made by Akhankhya and Team"
CURRENCY = "₹"

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
MODEL_PATH = MODELS_DIR / "credilens_model.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
SAMPLE_DATA_PATH = DATA_DIR / "sample_credit_data.csv"
STYLE_PATH = ASSETS_DIR / "style.css"
LOGO_PATH = ASSETS_DIR / "logo.svg"

# --------------------------------------------------------------------------- #
# Training settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
# A more interpretable model is preferred when its cross-validated ROC-AUC is
# within this tolerance of the best model.
AUC_TOLERANCE = 0.01
DEMO_ROWS = 5000
BACKGROUND_SIZE = 300

# Minimum requirements for an uploaded dataset
MIN_ROWS = 300
MIN_MINORITY_CLASS = 40
MAX_UPLOAD_MB = 20

# --------------------------------------------------------------------------- #
# Risk thresholds (user-configurable in the sidebar)
# --------------------------------------------------------------------------- #
DEFAULT_LOW_THRESHOLD = 0.15   # below this probability  -> Low Risk
DEFAULT_HIGH_THRESHOLD = 0.35  # at or above this        -> High Risk
RISK_LOW, RISK_MODERATE, RISK_HIGH = "Low Risk", "Moderate Risk", "High Risk"

# --------------------------------------------------------------------------- #
# Feature schema
# --------------------------------------------------------------------------- #
TARGET_COL = "default"  # 1 = defaulted / high-risk outcome, 0 = repaid

RAW_NUMERIC = [
    "age",
    "employment_years",
    "annual_income",
    "loan_amount",
    "loan_term_months",
    "monthly_obligations",
    "num_existing_loans",
]
RAW_CATEGORICAL = ["employment_status", "credit_history", "savings_level"]
RAW_FEATURES = [
    "age",
    "employment_status",
    "employment_years",
    "annual_income",
    "loan_amount",
    "loan_term_months",
    "credit_history",
    "monthly_obligations",
    "num_existing_loans",
    "savings_level",
]

# Columns the model actually consumes after feature engineering
MODEL_NUMERIC = [
    "age",
    "employment_years",
    "loan_term_months",
    "num_existing_loans",
    "log_annual_income",
    "log_loan_amount",
    "loan_to_income",
    "loan_payment_to_income",
    "obligations_to_income",
]
MODEL_CATEGORICAL = list(RAW_CATEGORICAL)

DEFAULT_CATEGORIES = {
    "employment_status": ["Salaried", "Self-employed", "Retired", "Student", "Unemployed"],
    "credit_history": ["Excellent", "Good", "Fair", "Poor", "No history"],
    "savings_level": ["Minimal", "Low", "Moderate", "High"],
}

# Inclusive validity ranges used for uploaded data and the assessment form.
VALID_RANGES = {
    "age": (18, 100),
    "employment_years": (0, 60),
    "annual_income": (1, 1_000_000_000),
    "loan_amount": (1, 1_000_000_000),
    "loan_term_months": (1, 480),
    "monthly_obligations": (0, 100_000_000),
    "num_existing_loans": (0, 50),
}

# Human readable names for model features and raw inputs
FEATURE_LABELS = {
    "age": "Age",
    "employment_status": "Employment status",
    "employment_years": "Employment duration",
    "annual_income": "Annual income",
    "loan_amount": "Loan amount",
    "loan_term_months": "Loan duration",
    "credit_history": "Credit history",
    "monthly_obligations": "Monthly obligations",
    "num_existing_loans": "Existing loans",
    "savings_level": "Savings level",
    "log_annual_income": "Annual income",
    "log_loan_amount": "Loan amount",
    "loan_to_income": "Loan relative to income",
    "loan_payment_to_income": "Loan repayment burden",
    "obligations_to_income": "Existing obligations burden",
}
# Engineered features whose value is displayed using the raw column
DISPLAY_SOURCE = {"log_annual_income": "annual_income", "log_loan_amount": "loan_amount"}

# --------------------------------------------------------------------------- #
# Palette (kept in sync with assets/style.css)
# --------------------------------------------------------------------------- #
PALETTE = {
    "ink": "#0B1220",
    "panel": "#121B2E",
    "line": "#22304A",
    "text": "#E6ECF8",
    "muted": "#8FA0BF",
    "gold": "#E3B55B",
    "ice": "#7FB2FF",
    "low": "#4FD1A5",
    "moderate": "#E3B55B",
    "high": "#FF6B6B",
}
RISK_COLORS = {
    RISK_LOW: PALETTE["low"],
    RISK_MODERATE: PALETTE["moderate"],
    RISK_HIGH: PALETTE["high"],
}
