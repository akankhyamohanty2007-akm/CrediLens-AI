import numpy as np
import pytest

from src import explainability as ex


def test_contributions_add_up_to_prediction(bundle, applicant):
    ctx = ex.build_explainer(bundle)
    r = ex.explain_applicant(ctx, applicant)
    if ctx.unit == "log-odds":
        total = ctx.base_value + r["contributions"]["contribution"].sum()
        assert 1 / (1 + np.exp(-total)) == pytest.approx(r["probability"], abs=1e-6)
    else:
        total = ctx.base_value + r["contributions"]["contribution"].sum()
        assert total == pytest.approx(r["probability"], abs=1e-3)


def test_direction_matches_inputs(bundle, applicant):
    ctx = ex.build_explainer(bundle)
    poor = ex.explain_applicant(ctx, dict(applicant, credit_history="Poor"))["contributions"].set_index("feature")
    excellent = ex.explain_applicant(ctx, dict(applicant, credit_history="Excellent"))["contributions"].set_index("feature")
    assert poor.loc["credit_history", "contribution"] > excellent.loc["credit_history", "contribution"]


def test_summary_mentions_real_top_factor(bundle, applicant):
    ctx = ex.build_explainer(bundle)
    r = ex.explain_applicant(ctx, dict(applicant, credit_history="Poor", savings_level="Minimal"))
    assert "%" in r["summary"] and "probability of default" in r["summary"]
    top_up = r["contributions"][r["contributions"]["contribution"] > 0].iloc[0]["label"].lower()
    assert top_up in r["summary"]


def test_fallback_without_shap_matches(bundle, applicant):
    ctx = ex.build_explainer(bundle)
    with_shap = ex.explain_applicant(ctx, applicant)["contributions"].set_index("feature")["contribution"]
    ctx._explainer = None
    without = ex.explain_applicant(ctx, applicant)["contributions"].set_index("feature")["contribution"]
    if ctx.unit == "log-odds":
        assert np.allclose(with_shap.sort_index(), without.sort_index(), atol=1e-6)


def test_occlusion_fallback_runs(bundle, applicant):
    from src import prediction

    ctx = ex.build_explainer(bundle)
    occ = ex._occlusion(ctx, prediction.applicant_to_frame(applicant))
    assert len(occ) == 10 and np.isfinite(occ).all()


def test_global_importance(bundle):
    ctx = ex.build_explainer(bundle)
    imp, method = ex.global_importance(ctx, bundle)
    assert len(imp) > 5 and (imp["importance"] >= 0).all() and method
