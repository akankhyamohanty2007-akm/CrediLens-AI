import json

import pytest

from src import config, history, prediction
from src.model_training import select_model


def test_probability_in_range_and_category(bundle, applicant):
    r = prediction.assess(bundle, applicant, 0.15, 0.35)
    assert 0 <= r["probability"] <= 1
    assert r["category"] in (config.RISK_LOW, config.RISK_MODERATE, config.RISK_HIGH)


def test_risky_applicant_scores_higher_than_safe(bundle, applicant):
    risky = dict(applicant, credit_history="Poor", savings_level="Minimal", loan_amount=3_000_000.0,
                 employment_status="Unemployed", loan_term_months=12)
    safe = dict(applicant, credit_history="Excellent", savings_level="High", loan_amount=100_000.0)
    p_risky = prediction.assess(bundle, risky, 0.15, 0.35)["probability"]
    p_safe = prediction.assess(bundle, safe, 0.15, 0.35)["probability"]
    assert p_risky > p_safe


@pytest.mark.parametrize("p,expected", [(0.05, config.RISK_LOW), (0.15, config.RISK_MODERATE),
                                         (0.34, config.RISK_MODERATE), (0.35, config.RISK_HIGH)])
def test_classify_risk_boundaries(p, expected):
    assert prediction.classify_risk(p, 0.15, 0.35) == expected


def test_classify_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        prediction.classify_risk(0.2, 0.5, 0.3)


def test_validate_applicant(applicant):
    cats = config.DEFAULT_CATEGORIES
    assert prediction.validate_applicant(applicant, cats) == []
    assert prediction.validate_applicant(dict(applicant, age=10), cats)
    assert prediction.validate_applicant(dict(applicant, employment_years=40.0), cats)
    assert prediction.validate_applicant(dict(applicant, monthly_obligations=500000.0), cats)
    assert prediction.validate_applicant(dict(applicant, credit_history="???"), cats)
    assert prediction.validate_applicant(dict(applicant, annual_income=None), cats)


def test_save_and_load_roundtrip(bundle, applicant, tmp_path):
    path, info = tmp_path / "m.joblib", tmp_path / "info.json"
    assert prediction.save_bundle(bundle, path, info)
    loaded = prediction.load_bundle(path)
    assert loaded is not None
    a = prediction.assess(bundle, applicant, 0.15, 0.35)["probability"]
    b = prediction.assess(loaded, applicant, 0.15, 0.35)["probability"]
    assert a == pytest.approx(b)
    assert json.loads(info.read_text())["model_name"] == bundle["model_name"]


def test_load_missing_or_corrupt_returns_none(tmp_path):
    assert prediction.load_bundle(tmp_path / "nope.joblib") is None
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    assert prediction.load_bundle(bad) is None


def test_model_selection_prefers_interpretable_within_tolerance():
    comp = [{"model": "Logistic Regression", "cv_auc_mean": 0.80, "cv_auc_std": 0.0},
            {"model": "Random Forest", "cv_auc_mean": 0.805, "cv_auc_std": 0.0}]
    assert select_model(comp)[0] == "Logistic Regression"
    comp[1]["cv_auc_mean"] = 0.85
    assert select_model(comp)[0] == "Random Forest"


def test_reference_sanitising():
    assert history.sanitize_reference("=cmd|' /C calc'!A0") == "cmd C calcA0"
    assert history.sanitize_reference("  APP-1042 ") == "APP-1042"
    assert len(history.sanitize_reference("x" * 100)) == 40
