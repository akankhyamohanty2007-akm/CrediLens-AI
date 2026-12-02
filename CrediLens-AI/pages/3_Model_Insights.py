"""Model comparison, evaluation and explainability overview."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

from src import charts, config, evaluation, explainability, ui

bundle = ui.get_active_bundle()
low, high = ui.get_thresholds()
info = bundle["dataset_info"]
y_test = bundle["y_test"]
probs = bundle["test_probs"][bundle["model_name"]]

ui.page_header("Model insights", "How the models were compared, how the chosen model performs, and what drives it.")
ui.note(f"{ui.data_badge(bundle)}. Metrics describe performance on this data only and do not transfer to real lending.")
st.write("")

tab_cmp, tab_perf, tab_xai, tab_data = st.tabs(["Model comparison", "Performance", "Explainability", "Dataset"])

with tab_cmp:
    st.markdown(f"**Selected model: {bundle['model_name']}**")
    st.write(bundle["selection_reason"])
    table = evaluation.comparison_table(bundle, high)
    fmt = {c: "{:.3f}" for c in ["CV ROC-AUC", "CV std", "Test ROC-AUC"]}
    fmt.update({c: "{:.1%}" for c in ["Accuracy", "Precision", "Recall (high risk)", "F1"]})
    st.dataframe(table.style.format(fmt), width="stretch", hide_index=True)
    st.caption(
        f"Cross-validation ({config.CV_FOLDS}-fold) runs on the training split only and drives selection. "
        f"Accuracy, precision, recall and F1 use the current high-risk threshold ({high:.0%}). "
        f"Models within {config.AUC_TOLERANCE:.2f} ROC-AUC of the best are treated as equal, and the most "
        "interpretable of them is chosen."
    )

with tab_perf:
    m = evaluation.classification_metrics(y_test, probs, high)
    c = st.columns(5)
    c[0].metric("Accuracy", f"{m['accuracy']:.1%}")
    c[1].metric("Precision", f"{m['precision']:.1%}")
    c[2].metric("Recall (high risk)", f"{m['recall']:.1%}")
    c[3].metric("F1-score", f"{m['f1']:.1%}")
    c[4].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    st.caption(f"Held-out test set: {len(y_test):,} applicants, {int(y_test.sum()):,} defaulted. "
               f"Threshold for the high-risk class: {high:.0%} (adjust in the sidebar).")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Confusion matrix**")
        st.plotly_chart(charts.confusion_matrix_fig(m["tn"], m["fp"], m["fn"], m["tp"]),
                        width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**ROC curve**")
        fpr, tpr, auc = evaluation.roc_points(y_test, probs)
        st.plotly_chart(charts.roc_fig(fpr, tpr, auc), width="stretch", config={"displayModeBar": False})
    st.markdown("**Recall and precision across thresholds**")
    st.plotly_chart(charts.sweep_fig(evaluation.threshold_sweep(y_test, probs), high),
                    width="stretch", config={"displayModeBar": False})
    st.caption(f"Lowering the threshold finds more defaulters (recall) but flags more applicants who would have repaid. "
               f"At {high:.0%}, the model misses {m['fn']:,} of {m['fn'] + m['tp']:,} defaulters.")

with tab_xai:
    ctx = ui.get_explainer(bundle)
    imp, method = explainability.global_importance(ctx, bundle)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Global feature importance**")
        st.plotly_chart(charts.importance_bar(imp, f"Mean absolute impact ({ctx.unit})"),
                        width="stretch", config={"displayModeBar": False})
        st.caption(f"Method: {method}, averaged over {len(ctx.background_raw)} reference applicants.")
    with right:
        st.markdown("**Permutation importance (test set)**")
        perm = bundle["permutation_importance"].copy()
        perm["label"] = perm["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
        st.plotly_chart(charts.importance_bar(perm.assign(importance=perm["importance"].clip(lower=0)),
                                              "Drop in ROC-AUC when the feature is shuffled"),
                        width="stretch", config={"displayModeBar": False})
        st.caption("A second, model-agnostic view: how much held-out ROC-AUC falls if one input is shuffled.")

    if isinstance(ctx.pipeline.named_steps["clf"], LogisticRegression):
        with st.expander("Logistic regression coefficients"):
            clf = ctx.pipeline.named_steps["clf"]
            coef = np.round(clf.coef_[0], 3)
            coefs = pd.DataFrame({"Encoded feature": [n.split("__", 1)[1] for n in ctx.feature_names],
                                  "Coefficient (log-odds per std. dev. / category)": coef,
                                  "Odds ratio": np.round(np.exp(coef), 3)})
            st.dataframe(coefs.sort_values("Odds ratio", ascending=False), width="stretch", hide_index=True)
            st.caption("Positive coefficients raise the odds of default; negative ones lower them. "
                       "Numeric features are standardised, so coefficients are comparable in size.")

    shap_data = explainability.shap_matrix(ctx)
    if shap_data is not None:
        with st.expander("SHAP distribution across reference applicants"):
            try:
                import matplotlib.pyplot as plt
                import shap

                values, X, names = shap_data
                short = [n.split("__", 1)[1] for n in names]
                plt.close("all")
                shap.summary_plot(values, X, feature_names=short, show=False, max_display=12, plot_size=(8, 5))
                fig = plt.gcf()
                fig.patch.set_facecolor(config.PALETTE["panel"])
                for ax in fig.axes:
                    ax.set_facecolor(config.PALETTE["panel"])
                    ax.tick_params(colors=config.PALETTE["text"])
                    ax.xaxis.label.set_color(config.PALETTE["text"])
                st.pyplot(fig, clear_figure=True)
                st.caption("Each dot is one applicant: position shows the push on predicted risk, colour shows the "
                           "feature value (red = high). Encoded columns are shown individually here.")
            except Exception as exc:  # noqa: BLE001 - optional visual
                st.info(f"The SHAP distribution plot is unavailable ({exc}).")

with tab_data:
    c = st.columns(4)
    c[0].metric("Rows", f"{info['n_rows']:,}")
    c[1].metric("Training / test", f"{info['n_train']:,} / {info['n_test']:,}")
    c[2].metric("Default rate", f"{info['default_rate']:.1%}")
    c[3].metric("Trained", bundle["trained_at"].replace(" UTC", ""))
    st.markdown(f"**Dataset:** {info.get('name', 'n/a')}")
    st.markdown(f"**Source:** {info.get('source', 'n/a')}")
    st.markdown(f"**Licence / usage:** {info.get('license', 'Not specified; check the data owner before sharing.')}")
    st.markdown(f"**Target (`{config.TARGET_COL}`):** {info.get('target_meaning', '1 = default (high risk), 0 = repaid')}")
    st.markdown("**Input features:** " + ", ".join(f"`{f}`" for f in info["features"]))
    st.caption(f"Software versions at training time: " + ", ".join(f"{k} {v}" for k, v in bundle["versions"].items()))
