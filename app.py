"""
DataPilot — Entry Point
An Evidence-First Generative AI Data Scientist
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="DataPilot",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Page imports ──────────────────────────────────────────────────────────────
from ui import overview, exploration, stats_page, ml_lab, ai_analyst, report  # noqa: E402  (import after set_page_config)


# ── Navigation config ─────────────────────────────────────────────────────────
_PAGES = {
    "🏠 Home": "home",
    "📊 Dataset Overview": "overview",
    "🔍 Exploration": "exploration",
    "📈 Statistics": "statistics",
    "🤖 ML Lab": "ml_lab",
    "🧠 AI Analyst": "ai_analyst",
    "📄 Report": "report",
}

_AVAILABLE = {"home", "overview", "exploration", "statistics", "ml_lab", "ai_analyst", "report"}


def main() -> None:
    # ── Sidebar navigation ────────────────────────────────────────────────
    with st.sidebar:
        st.title("✈️ DataPilot")
        st.caption("Evidence-First AI Data Scientist")
        st.divider()

        page_label = st.radio(
            "Navigate",
            list(_PAGES.keys()),
            label_visibility="collapsed",
        )
        page_key = _PAGES[page_label]

        # Dataset status indicator
        st.divider()
        if st.session_state.get("df") is not None:
            filename = st.session_state.get("filename", "dataset")
            profile = st.session_state.get("profile", {})
            shape = profile.get("shape", {})
            st.success(
                f"**{filename}**\n\n"
                f"{shape.get('rows', '?'):,} rows × {shape.get('cols', '?')} cols"
            )
        else:
            st.info("No dataset loaded.\nGo to **Dataset Overview** to upload.")

        st.divider()
        st.caption("DataPilot v1.0.0")

    # ── Page routing ──────────────────────────────────────────────────────
    if page_key not in _AVAILABLE:
        st.header(page_label)
        st.info(
            f"**{page_label}** is not yet available in this phase of development.\n\n"
            "Check back as the project progresses."
        )
        return

    if page_key == "home":
        _render_home()
    elif page_key == "overview":
        overview.render()
    elif page_key == "exploration":
        exploration.render()
    elif page_key == "statistics":
        stats_page.render()
    elif page_key == "ml_lab":
        ml_lab.render()
    elif page_key == "ai_analyst":
        ai_analyst.render()
    elif page_key == "report":
        report.render()


def _render_home() -> None:
    st.title("✈️ DataPilot")
    st.subheader("Your AI Data Scientist")
    st.caption("From Raw Data to Evidence-Based Insights.")
    st.divider()

    df_loaded = st.session_state.get("df") is not None

    if not df_loaded:
        st.markdown(
            """
            ### Welcome to DataPilot

            Upload a CSV or Excel dataset to begin.

            DataPilot will automatically perform:

            | Capability | Description |
            |-----------|-------------|
            | ✅ Dataset Profiling | Shape, types, missing values, duplicates |
            | ✅ Data Quality Analysis | Issues, warnings, cleaning suggestions |
            | ✅ Exploratory Data Analysis | Distributions, correlations, patterns |
            | ✅ Statistical Testing | Correlation, Chi-Square, T-Test, ANOVA |
            | ✅ Machine Learning | Classification and regression with CV |
            | ✅ Feature Importance | SHAP-based feature ranking |
            | ✅ Evidence Layer | Verified analytical results — no hallucination |
            | ✅ AI-Powered Analysis | Conversational analyst grounded in evidence |
            | ✅ Report Generation | Markdown, HTML, and PDF export |

            ---
            **Get started** → select **Dataset Overview** in the sidebar to upload a file.
            """
        )
    else:
        filename  = st.session_state.get("filename", "dataset")
        profile   = st.session_state.get("profile", {})
        shape     = profile.get("shape", {})

        st.success(f"Dataset loaded: **{filename}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows",    f"{shape.get('rows', '?'):,}")
        c2.metric("Columns", shape.get("cols", "?"))
        c3.metric("Numerical",   len(profile.get("numerical_cols", [])))
        c4.metric("Categorical", len(profile.get("categorical_cols", [])))

        st.divider()
        st.markdown("### Analysis Pipeline")

        steps = [
            ("📊 Dataset Overview",  "overview",   "profile"),
            ("🔍 Exploration",       "exploration", "eda_results"),
            ("📈 Statistics",        "statistics",  "stats_results"),
            ("🤖 ML Lab",            "ml_lab",      "ml_results"),
            ("🧠 AI Analyst",        "ai_analyst",  "evidence_package"),
            ("📄 Report",            "report",      "report_result"),
        ]

        for label, _page, key in steps:
            done = st.session_state.get(key) is not None
            icon = "✅" if done else "⬜"
            st.markdown(f"{icon} **{label}**")

        st.divider()
        st.caption(
            "DataPilot — Data Science × Machine Learning × Generative AI\n\n"
            "All numerical results are computed by Python. "
            "The local LLM interprets verified evidence — it never invents numbers."
        )


if __name__ == "__main__":
    main()
