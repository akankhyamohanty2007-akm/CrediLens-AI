"""Session-based assessment history.

Only a reference, timestamp, risk category, probability and model name are stored.
The applicant's financial inputs are deliberately NOT kept in the history.
History lives in ``st.session_state`` and disappears when the browser session ends.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

HISTORY_KEY = "assessment_history"
COLUMNS = ["Applicant reference", "Assessment date (UTC)", "Risk category", "Predicted risk probability", "Model"]


def sanitize_reference(text: str | None) -> str:
    """Keep letters, digits, space, dot, underscore and dash; protects CSV exports from formulas."""
    cleaned = re.sub(r"[^A-Za-z0-9 _.\-]", "", text or "").strip().lstrip("-. ")
    return cleaned[:40]


def get_history() -> list[dict]:
    return st.session_state.setdefault(HISTORY_KEY, [])


def add_record(probability: float, category: str, model_name: str, reference: str | None = None) -> dict:
    history = get_history()
    now = datetime.now(timezone.utc)
    ref = sanitize_reference(reference) or f"CL-{now:%Y%m%d}-{len(history) + 1:04d}"
    record = {
        COLUMNS[0]: ref,
        COLUMNS[1]: now.strftime("%Y-%m-%d %H:%M"),
        COLUMNS[2]: category,
        COLUMNS[3]: round(float(probability), 4),
        COLUMNS[4]: model_name,
    }
    history.append(record)
    return record


def history_frame() -> pd.DataFrame:
    return pd.DataFrame(get_history(), columns=COLUMNS)


def history_csv_bytes() -> bytes:
    return history_frame().to_csv(index=False).encode("utf-8")


def clear_history() -> None:
    st.session_state[HISTORY_KEY] = []
