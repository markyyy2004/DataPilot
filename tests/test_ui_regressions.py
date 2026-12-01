"""
Regression tests for verified Streamlit UI fixes:
1. Duplicate Plotly element IDs in ui/exploration.py (Relationship & Grouped tabs).
2. Non-numeric ML metric formatting (e.g. "averaging": "binary") in ui/ai_analyst.py.
3. Duplicate Plotly element IDs across models in ui/ml_lab.py.
"""

from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.evidence import build_evidence_package, get_session_from_state
from modules.ml_engine import run_ml_experiment
from modules.profiler import profile_dataset
from ui.ai_analyst import _format_metric_value, _get_primary_metric


def _sample_student_df() -> pd.DataFrame:
    return pd.read_csv("data/student_performance.csv")


def test_format_metric_value_handles_non_numeric_and_special_values():
    assert _format_metric_value("binary") == "binary"
    assert _format_metric_value("weighted") == "weighted"
    assert _format_metric_value(None) == "N/A"
    assert _format_metric_value(float("nan")) == "N/A"
    assert _format_metric_value(True) == "True"
    assert _format_metric_value(0.875) == "0.8750"
    assert _format_metric_value(3) == "3.0000"


def test_get_primary_metric_skips_non_numeric_values():
    assert _get_primary_metric({"averaging": "binary"}) == ("Score", 0.0)
    assert _get_primary_metric({"averaging": "binary", "f1": 0.91}) == ("F1", 0.91)


def test_exploration_no_duplicate_plotly_ids():
    def _run():
        from modules.profiler import profile_dataset
        from ui import exploration
        import pandas as pd
        import streamlit as st

        df = pd.read_csv("data/student_performance.csv")
        st.session_state["df"] = df
        st.session_state["profile"] = profile_dataset(df)
        st.session_state["filename"] = "student_performance.csv"
        exploration.render()

    at = AppTest.from_function(_run)
    at.run(timeout=30)
    assert not at.exception, f"Unexpected exception: {at.exception}"


def test_ml_lab_no_duplicate_plotly_ids_across_models():
    df = _sample_student_df()
    profile = profile_dataset(df)
    ml_results = run_ml_experiment(
        df=df,
        profile=profile,
        target_col="Passed",
        config={"test_size": 0.2, "random_state": 42, "run_cv": False},
    )

    def _run():
        from ui import ml_lab
        import streamlit as st

        ml_lab.render()

    at = AppTest.from_function(_run)
    at.session_state["df"] = df
    at.session_state["profile"] = profile
    at.session_state["filename"] = "student_performance.csv"
    at.session_state["ml_results"] = ml_results
    at.session_state["ml_cache_key"] = "cached"
    at.run(timeout=30)
    assert not at.exception, f"Unexpected exception: {at.exception}"


def test_ai_analyst_renders_ml_evidence_with_non_numeric_averaging():
    df = _sample_student_df()
    profile = profile_dataset(df)
    ml_results = run_ml_experiment(
        df=df,
        profile=profile,
        target_col="Passed",
        config={"test_size": 0.2, "random_state": 42, "run_cv": False},
    )
    state = {
        "df": df,
        "profile": profile,
        "filename": "student_performance.csv",
        "ml_results": ml_results,
    }
    package = build_evidence_package(get_session_from_state(state))

    def _run():
        from ui import ai_analyst
        import streamlit as st

        ai_analyst.render()

    at = AppTest.from_function(_run)
    at.session_state["df"] = df
    at.session_state["profile"] = profile
    at.session_state["filename"] = "student_performance.csv"
    at.session_state["ml_results"] = ml_results
    at.session_state["evidence_package"] = package
    at.run(timeout=30)
    assert not at.exception, f"Unexpected exception: {at.exception}"
