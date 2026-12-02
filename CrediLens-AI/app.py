"""CrediLens AI - entry point (run with: streamlit run app.py)."""
import html

import streamlit as st

from src import config, explainability, ui

st.set_page_config(
    page_title=f"{config.APP_NAME} | {config.APP_TAGLINE}",
    page_icon=":material/search_insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Illustrative applicant used for the landing-page example (inputs are fixed; output is the real model's)
EXAMPLE_APPLICANT = dict(
    age=31, employment_status="Salaried", employment_years=4.0, annual_income=720000,
    loan_amount=650000, loan_term_months=36, credit_history="Fair", monthly_obligations=6500,
    num_existing_loans=2, savings_level="Low",
)


def home() -> None:
    bundle = ui.get_active_bundle()
    low, high = ui.get_thresholds()
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown(
            '<div class="cl-hero"><h1>Credit decisions you can explain.</h1>'
            '<p class="lead">CrediLens AI estimates an applicant\'s default risk with interpretable models '
            "and shows exactly which factors moved the estimate, in plain language and in numbers.</p></div>",
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1.1, 1, 0.6])
        if c1.button("Assess an applicant", type="primary", width="stretch"):
            st.switch_page("pages/2_Credit_Assessment.py")
        if c2.button("See model insights", width="stretch"):
            st.switch_page("pages/3_Model_Insights.py")
        st.markdown("")
        ui.note(f"{ui.data_badge(bundle)}. Estimates are statistical, not a lending decision.")

    with right:
        try:
            from src import prediction

            ctx = ui.get_explainer(bundle)
            result = explainability.explain_applicant(ctx, EXAMPLE_APPLICANT)
            category = prediction.classify_risk(result["probability"], low, high)
            st.markdown(
                '<div class="cl-card"><h4>Worked example</h4>'
                '<p style="margin-bottom:.7rem">A sample applicant (fixed illustrative inputs). '
                "Everything below is computed live by the model.</p>"
                f"{ui.risk_badge(category)} "
                f'<span class="cl-muted">&nbsp;{result["probability"]:.0%} estimated default probability</span>'
                f'<div style="margin-top:.7rem">{ui.factor_bars_html(result["contributions"], 5)}</div>'
                '<p style="margin-top:.6rem;font-size:.82rem">Red bars raise the estimate, green bars lower it.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
        except Exception as exc:  # noqa: BLE001 - the landing page must never crash
            st.warning(f"Worked example unavailable: {html.escape(str(exc))}")

    st.markdown("")
    st.markdown("### What you can do here")
    cols = st.columns(4, gap="medium")
    items = [
        ("Interpretable models", "Logistic regression, decision tree and random forest are compared; the most "
                                 "transparent model that performs well is selected."),
        ("Per-applicant explanations", "SHAP-based contributions show which inputs raised or lowered each estimate."),
        ("Honest evaluation", "Accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve are all "
                              "measured on a held-out test set."),
        ("Bring your own data", "Upload a CSV, review validation feedback and train a model on it within your session."),
    ]
    for col, (title, body) in zip(cols, items):
        col.markdown(ui.card(title, body), unsafe_allow_html=True)


ui.inject_css()
try:
    st.logo(str(config.LOGO_PATH), size="large")
except Exception:  # noqa: BLE001 - logo is cosmetic
    pass

pages = [
    st.Page(home, title="Home", icon=":material/home:", default=True),
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/space_dashboard:"),
    st.Page("pages/2_Credit_Assessment.py", title="Credit Assessment", icon=":material/fact_check:"),
    st.Page("pages/3_Model_Insights.py", title="Model Insights", icon=":material/query_stats:"),
    st.Page("pages/4_Data_Upload.py", title="Data Upload", icon=":material/upload_file:"),
    st.Page("pages/5_About.py", title="About", icon=":material/info:"),
]
current = st.navigation(pages)
ui.sidebar_controls()
current.run()
ui.render_footer()
