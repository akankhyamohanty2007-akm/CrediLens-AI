"""Credit risk assessment form, prediction and explanation."""
import streamlit as st

from src import charts, config, explainability, history, prediction, ui

bundle = ui.get_active_bundle()
cats = bundle["categories"]
low, high = ui.get_thresholds()
cur = config.CURRENCY

ui.page_header("Credit risk assessment", "Enter the applicant's details to estimate default risk and see what drives it.")


def _index(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


with st.form("assessment_form"):
    reference = st.text_input("Applicant reference (optional)", max_chars=40, placeholder="e.g. APP-1042",
                              help="Letters, numbers, spaces, dots, dashes and underscores. A reference is generated if left blank.")
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        age = st.number_input("Age", min_value=18, max_value=80, value=35, step=1)
        employment_status = st.selectbox("Employment status", cats["employment_status"],
                                         index=_index(cats["employment_status"], "Salaried"))
        employment_years = st.number_input("Employment duration (years)", min_value=0.0, max_value=50.0,
                                           value=5.0, step=0.5)
    with c2:
        annual_income = st.number_input(f"Annual income ({cur})", min_value=10_000, max_value=50_000_000,
                                        value=700_000, step=10_000)
        loan_amount = st.number_input(f"Loan amount ({cur})", min_value=5_000, max_value=100_000_000,
                                      value=300_000, step=5_000)
        loan_term_months = st.number_input("Loan duration (months)", min_value=6, max_value=360, value=36, step=6)
    with c3:
        credit_history = st.selectbox("Credit history", cats["credit_history"],
                                      index=_index(cats["credit_history"], "Good"))
        num_existing_loans = st.number_input("Number of existing loans", min_value=0, max_value=20, value=1, step=1)
        monthly_obligations = st.number_input(f"Existing monthly obligations ({cur})", min_value=0,
                                              max_value=10_000_000, value=5_000, step=500,
                                              help="Total monthly repayments on existing debts.")
        savings_level = st.selectbox("Savings / account balance", cats["savings_level"],
                                     index=_index(cats["savings_level"], "Moderate"))
    submitted = st.form_submit_button("Assess credit risk", type="primary")

if submitted:
    inputs = dict(
        age=int(age), employment_status=employment_status, employment_years=float(employment_years),
        annual_income=float(annual_income), loan_amount=float(loan_amount),
        loan_term_months=int(loan_term_months), credit_history=credit_history,
        monthly_obligations=float(monthly_obligations), num_existing_loans=int(num_existing_loans),
        savings_level=savings_level,
    )
    problems = prediction.validate_applicant(inputs, cats)
    if problems:
        st.session_state.pop("last_assessment", None)
        for p in problems:
            st.error(p)
    else:
        try:
            result = prediction.assess(bundle, inputs, low, high)
            explanation = explainability.explain_applicant(ui.get_explainer(bundle), inputs)
        except Exception as exc:  # noqa: BLE001 - never crash on a bad prediction
            st.error(f"The assessment could not be completed: {exc}")
        else:
            record = history.add_record(result["probability"], result["category"], bundle["model_name"], reference)
            st.session_state["last_assessment"] = {"result": result, "explanation": explanation,
                                                   "reference": record["Applicant reference"]}

last = st.session_state.get("last_assessment")
if last:
    result, exp = last["result"], last["explanation"]
    st.markdown("---")
    st.markdown(f"### Result for {last['reference']}")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.plotly_chart(charts.risk_gauge(result["probability"], result["low_threshold"],
                                          result["high_threshold"], result["category"]),
                        width="stretch", config={"displayModeBar": False})
        st.markdown(ui.risk_badge(result["category"]), unsafe_allow_html=True)
        st.caption(
            f"Low risk below {result['low_threshold']:.0%} · Moderate risk up to {result['high_threshold']:.0%} · "
            f"High risk from {result['high_threshold']:.0%}. Change these in the sidebar for future assessments."
        )
    with right:
        st.markdown("**Why this estimate**")
        st.write(exp["summary"])
        st.plotly_chart(charts.contribution_bar(exp["contributions"], exp["unit"]),
                        width="stretch", config={"displayModeBar": False})
    st.caption(f"Explanation method: {exp['method']}. Contributions are calculated from the model for this "
               "applicant's inputs compared with a reference group of training applicants.")

    with st.expander("All factors"):
        table = exp["contributions"][["label", "value", "effect", "share"]].rename(
            columns={"label": "Factor", "value": "Applicant value", "effect": "Effect", "share": "Share of total impact"})
        table["Share of total impact"] = table["Share of total impact"].map(lambda v: f"{v:.0%}")
        st.dataframe(table, width="stretch", hide_index=True)

    ui.note(
        "This is a statistical estimate from a model trained on "
        f"{'synthetic demonstration' if bundle['dataset_info'].get('is_synthetic') else 'the uploaded'} data. "
        "It does not state that this applicant will or will not repay, and it is not a lending decision."
    )
