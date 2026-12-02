"""Upload a CSV dataset, validate it and train a model on it for this session."""
import streamlit as st

from src import config, data_loader, evaluation, ui
from src.model_training import train_and_evaluate

ui.page_header("Data upload", "Validate your own credit dataset and train a model on it. Nothing is saved to disk.")

bundle_now = ui.get_active_bundle()
if ui.using_custom_model():
    st.success(f"Active model: trained on your upload ({bundle_now['dataset_info'].get('name')}).")
    if st.button("Switch back to the demo model"):
        st.session_state.pop(ui.CUSTOM_KEY, None)
        st.session_state.pop("last_assessment", None)
        st.rerun()
else:
    ui.note("Active model: demo model trained on synthetic data. Upload a CSV to replace it for this session.")

st.write("")
with st.expander("Required format", expanded=not ui.using_custom_model()):
    st.markdown(
        "One row per past loan. Column names are matched ignoring case and spaces.\n\n"
        + "\n".join(f"- `{c}`" + (" (number)" if c in config.RAW_NUMERIC else " (category)") for c in config.RAW_FEATURES)
        + f"\n- a binary target column, `{config.TARGET_COL}` by default (you can choose another one below)\n\n"
        f"At least {config.MIN_ROWS} rows and {config.MIN_MINORITY_CLASS} rows in the smaller class are needed."
    )
    template = data_loader.generate_synthetic_dataset(200, seed=11, missing_rate=0.0)
    st.download_button("Download a template CSV (synthetic example rows)", template.to_csv(index=False).encode("utf-8"),
                       "credilens_template.csv", "text/csv")

uploaded = st.file_uploader("Upload CSV", type=["csv"], help=f"Up to {config.MAX_UPLOAD_MB} MB")

if uploaded is not None:
    try:
        raw = data_loader.read_uploaded_csv(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.markdown(f"**Preview** · {len(raw):,} rows × {raw.shape[1]} columns")
    st.dataframe(raw.head(10), width="stretch", hide_index=True)

    norm_cols = [data_loader.normalise_column_name(c) for c in raw.columns]
    candidates = data_loader.target_candidates(raw.set_axis(norm_cols, axis=1))
    default_idx = norm_cols.index(config.TARGET_COL) if config.TARGET_COL in norm_cols else (
        norm_cols.index(candidates[0]) if candidates else 0)
    target = st.selectbox("Target column (1 / yes = defaulted)", norm_cols, index=default_idx)

    labels = sorted({data_loader._label_key(v) for v in raw.iloc[:, norm_cols.index(target)].dropna().unique()})
    positive = None
    if len(labels) == 2 and set(labels) != {"0", "1"}:
        positive = st.selectbox("Which value means the applicant defaulted (high risk)?", labels)

    report = data_loader.validate_dataset(raw, target_col=target, positive_label=positive)
    for e in report.errors:
        st.error(e)
    for w in report.warnings:
        st.warning(w)

    if report.ok:
        st.success(f"Dataset is valid: {report.info['rows_used']:,} usable rows, "
                   f"default rate {report.info['default_rate']:.1%}.")
        if st.button("Train model on this dataset", type="primary"):
            try:
                with st.spinner("Training and comparing three models..."):
                    name = getattr(uploaded, "name", "uploaded.csv")
                    info = {
                        "name": f"Uploaded file: {name}",
                        "source": "User upload (kept in memory for this session only)",
                        "is_synthetic": False,
                        "license": "Provided by the user; confirm you have the right to use it.",
                        "target": target,
                        "target_meaning": f"{config.TARGET_COL} = 1 when '{report.info['positive_label']}' in column '{target}'",
                    }
                    new_bundle = train_and_evaluate(report.cleaned, info)
                st.session_state[ui.CUSTOM_KEY] = new_bundle
                st.session_state.pop("last_assessment", None)
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - training problems must not crash the app
                st.error(f"Training failed: {exc}")

if ui.using_custom_model():
    b = st.session_state[ui.CUSTOM_KEY]
    _, high = ui.get_thresholds()
    m = evaluation.classification_metrics(b["y_test"], b["test_probs"][b["model_name"]], high)
    st.markdown("### Results on your held-out test set")
    c = st.columns(5)
    c[0].metric("Accuracy", f"{m['accuracy']:.1%}")
    c[1].metric("Precision", f"{m['precision']:.1%}")
    c[2].metric("Recall (high risk)", f"{m['recall']:.1%}")
    c[3].metric("F1-score", f"{m['f1']:.1%}")
    c[4].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    st.write(f"Selected **{b['model_name']}**. {b['selection_reason']}")
    st.caption("Open Model Insights for the confusion matrix, ROC curve and feature importance, "
               "or Credit Assessment to score applicants with this model.")
