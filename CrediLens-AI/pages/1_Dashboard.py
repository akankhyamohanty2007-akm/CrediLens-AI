"""Dashboard: session assessments, applicant history and model performance."""
import streamlit as st

from src import charts, config, evaluation, history, ui

bundle = ui.get_active_bundle()
low, high = ui.get_thresholds()

ui.page_header("Dashboard", "Assessments from this session and how well the model performs on held-out data.")

# ------------------------------------------------------------------ session ---
st.markdown("### This session")
frame = history.history_frame()
if frame.empty:
    ui.empty_state(
        "No assessments yet",
        "Assess an applicant and the totals, risk mix and history will appear here.",
    )
    if st.button("Start an assessment", type="primary"):
        st.switch_page("pages/2_Credit_Assessment.py")
else:
    probs = frame["Predicted risk probability"]
    counts = frame["Risk category"].value_counts().to_dict()
    c = st.columns(5)
    c[0].metric("Applicants analysed", len(frame))
    c[1].metric("Low risk", counts.get(config.RISK_LOW, 0))
    c[2].metric("Moderate risk", counts.get(config.RISK_MODERATE, 0))
    c[3].metric("High risk", counts.get(config.RISK_HIGH, 0))
    c[4].metric("Average predicted risk", f"{probs.mean():.1%}")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Risk distribution**")
        st.plotly_chart(charts.category_bar(counts), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**Predicted probabilities**")
        st.plotly_chart(charts.probability_hist(probs, low, high), width="stretch",
                        config={"displayModeBar": False})

    st.markdown("**Applicant history**")
    shown = frame.copy()
    shown["Predicted risk probability"] = shown["Predicted risk probability"].map(lambda v: f"{v:.1%}")
    st.dataframe(shown.iloc[::-1], width="stretch", hide_index=True)
    b1, b2, _ = st.columns([1, 1, 3])
    b1.download_button("Download CSV", history.history_csv_bytes(), "credilens_assessment_history.csv",
                       "text/csv", width="stretch")
    if b2.button("Clear history", width="stretch"):
        history.clear_history()
        st.rerun()
    st.caption("History keeps only the reference, time, category, probability and model. "
               "Financial inputs are not stored, and history is cleared when this session ends.")

# -------------------------------------------------------------------- model ---
st.markdown("### Model performance (held-out test set)")
y_test, probs_test = bundle["y_test"], bundle["test_probs"][bundle["model_name"]]
m = evaluation.classification_metrics(y_test, probs_test, high)
c = st.columns(5)
c[0].metric("Accuracy", f"{m['accuracy']:.1%}")
c[1].metric("Precision", f"{m['precision']:.1%}", help="Of applicants flagged high risk, the share who defaulted.")
c[2].metric("Recall", f"{m['recall']:.1%}", help="Of applicants who defaulted, the share flagged high risk.")
c[3].metric("F1-score", f"{m['f1']:.1%}")
c[4].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
st.caption(
    f"{bundle['model_name']} · precision, recall, F1 and accuracy are measured at the current high-risk "
    f"threshold ({high:.0%}) on {len(y_test):,} unseen applicants. {ui.data_badge(bundle)}."
)
st.markdown("**Predicted risk across the test set**")
st.plotly_chart(charts.probability_hist(probs_test, low, high), width="stretch",
                config={"displayModeBar": False})
