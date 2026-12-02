"""About: purpose, method, limits and credits."""
import streamlit as st

from src import config, ui

ui.page_header("About CrediLens AI", config.APP_TAGLINE)

st.markdown(
    "CrediLens AI estimates how likely a loan applicant is to default and explains the estimate. "
    "It is built for learning and decision support, so the reasoning behind every score is visible."
)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("### How it works")
    st.markdown(
        "1. **Prepare**: applicant fields are cleaned, affordability ratios (loan-to-income, repayment burden, "
        "obligations burden) are derived, numbers are scaled and categories one-hot encoded.\n"
        "2. **Compare**: logistic regression, a shallow decision tree and a random forest are scored with "
        "stratified cross-validation on the training split.\n"
        "3. **Select**: the most interpretable model within 0.01 ROC-AUC of the best is chosen.\n"
        "4. **Evaluate**: precision, recall, F1, ROC-AUC, confusion matrix and ROC curve are measured on a "
        "held-out test set that was never used for fitting or selection.\n"
        "5. **Explain**: SHAP values (or an exact linear equivalent) show how each input moved the prediction."
    )
    st.markdown("### Risk categories")
    st.markdown(
        "The sidebar thresholds turn a probability into **Low**, **Moderate** or **High** risk. "
        "Lower the high-risk threshold to catch more defaults at the cost of more false alarms."
    )
with c2:
    st.markdown("### Limits to keep in mind")
    st.markdown(
        "- The bundled model learns from **synthetic** data, so its numbers show how the pipeline behaves, "
        "not how real borrowers behave.\n"
        "- Predictions are probabilities from past patterns. They are not guarantees about any person.\n"
        "- Models can reflect bias in their training data. Review fairness before using any model on people.\n"
        "- This is not a bank-approved lending system, and no real lending decision should rely on it.\n"
        "- Assessment history lives in your browser session and keeps no financial inputs."
    )
    st.markdown("### Data")
    st.markdown(
        "Without an upload, the app uses a seeded synthetic dataset generated in `src/data_loader.py`. "
        "Uploaded files are processed in memory for your session and are not written to disk."
    )

st.markdown("### Credits")
st.markdown(f"{config.APP_NAME} · {config.FOOTER_TEXT}")
