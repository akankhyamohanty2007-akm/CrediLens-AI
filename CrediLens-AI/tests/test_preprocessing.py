import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocessing import add_engineered_features, build_pipeline, transformed_feature_names
from sklearn.linear_model import LogisticRegression


def test_engineered_ratios(applicant):
    out = add_engineered_features(pd.DataFrame([applicant])).iloc[0]
    assert out["loan_to_income"] == pytest.approx(0.5)
    assert out["loan_payment_to_income"] == pytest.approx((400000 / 36) / (800000 / 12))
    assert out["obligations_to_income"] == pytest.approx(6000 / (800000 / 12))
    assert out["log_loan_amount"] == pytest.approx(np.log(400000))


def test_zero_income_gives_nan_not_inf(applicant):
    applicant["annual_income"] = 0.0
    out = add_engineered_features(pd.DataFrame([applicant])).iloc[0]
    assert np.isnan(out["loan_to_income"]) and not np.isinf(out["loan_to_income"])


def test_missing_column_raises_clear_error(applicant):
    frame = pd.DataFrame([applicant]).drop(columns=["age"])
    with pytest.raises(ValueError, match="age"):
        add_engineered_features(frame)


def test_pipeline_handles_missing_and_unseen_categories(demo_df, applicant):
    X, y = demo_df[config.RAW_FEATURES], demo_df[config.TARGET_COL]
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    odd = dict(applicant, credit_history="Brand new category", employment_years=None, savings_level=None)
    prob = pipe.predict_proba(pd.DataFrame([odd]))[:, 1][0]
    assert 0 <= prob <= 1


def test_single_row_matches_batch_transform(demo_df):
    """Prediction-time preprocessing must equal training-time preprocessing."""
    X, y = demo_df[config.RAW_FEATURES], demo_df[config.TARGET_COL]
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    batch = pipe[:-1].transform(X.iloc[:5])
    single = np.vstack([pipe[:-1].transform(X.iloc[[i]]) for i in range(5)])
    assert np.allclose(batch, single)


def test_no_nan_after_transform_and_names_match(demo_df):
    X, y = demo_df[config.RAW_FEATURES], demo_df[config.TARGET_COL]
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    Xt = pipe[:-1].transform(X)
    assert not np.isnan(Xt).any()
    assert Xt.shape[1] == len(transformed_feature_names(pipe))
