"""Smoke tests that run each Streamlit page headlessly with streamlit.testing."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config

def _p(name):
    return str(config.ROOT_DIR / name)


PAGES = ["pages/1_Dashboard.py", "pages/2_Credit_Assessment.py", "pages/3_Model_Insights.py",
         "pages/4_Data_Upload.py", "pages/5_About.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(_p(page), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_entry_point_renders_and_has_footer():
    at = AppTest.from_file(_p("app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(config.FOOTER_TEXT in m.value for m in at.markdown)


def test_assessment_flow_adds_history():
    at = AppTest.from_file(_p("pages/2_Credit_Assessment.py"), default_timeout=180).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    history = at.session_state["assessment_history"]
    assert len(history) == 1 and 0 <= history[0]["Predicted risk probability"] <= 1
    assert "Applicant reference" in history[0] and "Income" not in str(history[0].keys())


def test_invalid_applicant_shows_error_and_no_history():
    at = AppTest.from_file(_p("pages/2_Credit_Assessment.py"), default_timeout=180).run()
    at.number_input[1].set_value(40.0)  # employment years, with default age 35
    at.button[0].click().run()
    assert at.error
    assert not at.session_state["assessment_history"] if "assessment_history" in at.session_state else True
