"""Streamlit UI helpers: theme, shared components and model access."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src import config, explainability, prediction

LOW_KEY, HIGH_KEY, CUSTOM_KEY = "thr_low", "thr_high", "custom_bundle"


# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    try:
        css = config.STYLE_PATH.read_text(encoding="utf-8")
    except OSError:
        css = ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(f'<div class="cl-footer">{html.escape(config.FOOTER_TEXT)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="cl-page-title"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> str:
    return f'<div class="cl-card"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>'


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="cl-empty"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="cl-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def risk_badge(category: str) -> str:
    css = {config.RISK_LOW: "low", config.RISK_MODERATE: "moderate", config.RISK_HIGH: "high"}[category]
    return f'<span class="cl-badge {css}">{html.escape(category)}</span>'


def factor_bars_html(contrib: pd.DataFrame, n: int = 5) -> str:
    """Compact bar list of the strongest factors (width = share of total absolute impact)."""
    top = contrib.head(n)
    peak = float(top["share"].max()) or 1.0
    rows = []
    for r in top.itertuples():
        cls = "up" if r.contribution > 0 else "down"
        width = max(4, int(100 * r.share / peak))
        rows.append(
            f'<div class="cl-factor"><span class="name">{html.escape(r.label)}</span>'
            f'<span class="val">{html.escape(r.value)}</span>'
            f'<div class="bar"><span class="{cls}" style="width:{width}%"></span></div></div>'
        )
    return "".join(rows)


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
def get_thresholds() -> tuple[float, float]:
    """Current (low, high) risk thresholds; defaults apply if the sidebar has not run."""
    low = float(st.session_state.get(LOW_KEY, config.DEFAULT_LOW_THRESHOLD))
    high = float(st.session_state.get(HIGH_KEY, config.DEFAULT_HIGH_THRESHOLD))
    if low >= high:
        return config.DEFAULT_LOW_THRESHOLD, config.DEFAULT_HIGH_THRESHOLD
    return low, high


def sidebar_controls() -> None:
    """Risk-threshold sliders and the standing disclaimer (rendered in the sidebar)."""
    st.sidebar.markdown("### Risk thresholds")
    st.session_state.setdefault(LOW_KEY, config.DEFAULT_LOW_THRESHOLD)
    st.session_state.setdefault(HIGH_KEY, config.DEFAULT_HIGH_THRESHOLD)
    low = st.sidebar.slider(
        "Low risk below", 0.05, 0.50, step=0.01, key=LOW_KEY,
        help="Predicted default probabilities under this value are labelled Low Risk.",
    )
    high_min = round(low + 0.05, 2)
    if st.session_state[HIGH_KEY] < high_min:
        st.session_state[HIGH_KEY] = high_min
    st.sidebar.slider(
        "High risk from", high_min, 0.95, step=0.01, key=HIGH_KEY,
        help="Probabilities at or above this value are labelled High Risk. Between the two is Moderate Risk. "
             "A lower value catches more defaults (higher recall) but flags more good applicants.",
    )
    st.sidebar.caption(
        "CrediLens AI is a decision-support and educational tool. It is not a bank-approved lending system."
    )


# --------------------------------------------------------------------------- #
# Model access
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Preparing the demo model (first run only)...")
def _default_bundle() -> dict:
    return prediction.load_or_train_default()


@st.cache_resource(show_spinner=False)
def _explainer_for(key: str, _bundle: dict):
    return explainability.build_explainer(_bundle)


def using_custom_model() -> bool:
    return st.session_state.get(CUSTOM_KEY) is not None


def get_active_bundle() -> dict:
    """The uploaded-data model if one was trained this session, else the demo model.

    If no saved model exists it is trained automatically, so the app never starts empty.
    """
    custom = st.session_state.get(CUSTOM_KEY)
    if custom is not None:
        return custom
    try:
        return _default_bundle()
    except Exception as exc:  # noqa: BLE001
        st.error(f"The demo model could not be prepared: {exc}")
        st.info("Run `python train_model.py` in the project folder, then reload this page.")
        st.stop()


def get_explainer(bundle: dict):
    return _explainer_for(f"{bundle['trained_at']}|{bundle['model_name']}|{bundle['dataset_info'].get('name')}", bundle)


def data_badge(bundle: dict) -> str:
    info = bundle["dataset_info"]
    if info.get("is_synthetic"):
        return "Demo model trained on synthetic data"
    return f"Model trained on your upload: {info.get('name', 'uploaded dataset')}"
