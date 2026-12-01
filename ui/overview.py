"""
overview.py — Dataset Overview page

Renders the file uploader and all profiling results.
Stores the loaded DataFrame and profile in st.session_state so other
pages can access them without re-loading.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_loader import load_dataset
from modules.profiler import profile_dataset


# ── Session-state keys ────────────────────────────────────────────────────────
_KEY_DF = "df"
_KEY_PROFILE = "profile"
_KEY_FILENAME = "filename"


def render() -> None:
    st.header("📊 Dataset Overview")

    _render_uploader()

    if st.session_state.get(_KEY_DF) is None:
        st.info(
            "Upload a CSV or Excel file above to begin. "
            "DataPilot will automatically profile the dataset and prepare it for "
            "Exploration, Statistics, ML, and AI Analysis."
        )
        return

    df: pd.DataFrame = st.session_state[_KEY_DF]
    profile: dict = st.session_state[_KEY_PROFILE]
    _render_summary_cards(profile)
    _render_column_type_chart(profile)
    _render_column_table(profile)
    _render_missing_heatmap(df, profile)
    _render_data_preview(df)


# ── Sub-renderers ─────────────────────────────────────────────────────────────

def _render_uploader() -> None:
    st.subheader("Upload Dataset")
    uploaded = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Maximum 50 MB. First sheet is used for Excel files.",
    )

    if uploaded is not None:
        # Only reload if a different file is uploaded
        if uploaded.name != st.session_state.get(_KEY_FILENAME):
            with st.spinner(f"Loading **{uploaded.name}** …"):
                try:
                    df = load_dataset(uploaded)
                    profile = profile_dataset(df)
                    st.session_state[_KEY_DF] = df
                    st.session_state[_KEY_PROFILE] = profile
                    st.session_state[_KEY_FILENAME] = uploaded.name
                    st.success(
                        f"Loaded **{uploaded.name}** — "
                        f"{profile['shape']['rows']:,} rows × "
                        f"{profile['shape']['cols']:,} columns"
                    )
                except ValueError as e:
                    st.error(f"Upload failed: {e}")
                    # Clear stale state
                    for key in (_KEY_DF, _KEY_PROFILE, _KEY_FILENAME):
                        st.session_state.pop(key, None)
    elif st.session_state.get(_KEY_DF) is not None:
        st.info(
            f"Using **{st.session_state[_KEY_FILENAME]}** already loaded this session. "
            "Upload a new file to replace it."
        )


def _render_summary_cards(profile: dict) -> None:
    st.subheader("Dataset Summary")
    shape = profile["shape"]
    missing = profile["missing"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Rows", f"{shape['rows']:,}")
    c2.metric("Columns", f"{shape['cols']:,}")
    c3.metric("Numerical", len(profile["numerical_cols"]))
    c4.metric("Categorical", len(profile["categorical_cols"]))
    c5.metric(
        "Missing Cells",
        f"{missing['missing_cells']:,}",
        delta=f"{missing['missing_pct']:.1f}%",
        delta_color="inverse",
    )
    c6.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    st.caption(f"Memory usage: {profile['memory_mb']:.2f} MB")


def _render_column_type_chart(profile: dict) -> None:
    counts = {
        "Numerical": len(profile["numerical_cols"]),
        "Categorical": len(profile["categorical_cols"]),
        "Datetime": len(profile["datetime_cols"]),
    }
    counts = {k: v for k, v in counts.items() if v > 0}
    if not counts:
        return

    fig = px.pie(
        names=list(counts.keys()),
        values=list(counts.values()),
        title="Column Types",
        color_discrete_map={
            "Numerical": "#4C78A8",
            "Categorical": "#F58518",
            "Datetime": "#54A24B",
        },
        hole=0.4,
    )
    fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=260)

    col_chart, col_space = st.columns([1, 2])
    with col_chart:
        st.plotly_chart(fig, use_container_width=True)


def _render_column_table(profile: dict) -> None:
    st.subheader("Column Details")

    rows = []
    for col, info in profile["columns"].items():
        row: dict = {
            "Column": col,
            "Type": info["kind"].capitalize(),
            "Dtype": info["dtype"],
            "Unique": info["unique_count"],
            "Missing": info["missing_count"],
            "Missing %": f"{info['missing_pct']:.1f}%",
        }
        if info["kind"] == "numerical":
            row["Min"] = _fmt(info.get("min"))
            row["Max"] = _fmt(info.get("max"))
            row["Mean"] = _fmt(info.get("mean"))
            row["Std"] = _fmt(info.get("std"))
        else:
            row["Min"] = "—"
            row["Max"] = "—"
            row["Mean"] = "—"
            row["Std"] = "—"
        rows.append(row)

    import pandas as pd
    table_df = pd.DataFrame(rows)
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    # Expandable section: categorical top values
    cat_cols = profile["categorical_cols"]
    if cat_cols:
        with st.expander("Categorical column — top values"):
            selected = st.selectbox("Select a categorical column", cat_cols)
            top = profile["columns"][selected].get("top_values", {})
            if top:
                top_df = pd.DataFrame(
                    list(top.items()), columns=["Value", "Count"]
                )
                fig = px.bar(
                    top_df,
                    x="Value",
                    y="Count",
                    title=f"Top values: {selected}",
                    color_discrete_sequence=["#F58518"],
                )
                fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=300)
                st.plotly_chart(fig, use_container_width=True)


def _render_missing_heatmap(df: pd.DataFrame, profile: dict) -> None:
    missing_info = profile["missing"]
    if missing_info["missing_cells"] == 0:
        st.success("No missing values detected.")
        return

    st.subheader("Missing Values")
    per_col = missing_info["per_column"]
    cols_with_missing = {
        col: info for col, info in per_col.items() if info["count"] > 0
    }

    import pandas as pd
    miss_df = pd.DataFrame(
        [
            {"Column": col, "Missing Count": info["count"], "Missing %": info["pct"]}
            for col, info in cols_with_missing.items()
        ]
    ).sort_values("Missing Count", ascending=False)

    fig = px.bar(
        miss_df,
        x="Column",
        y="Missing %",
        title="Missing Values per Column (%)",
        color="Missing %",
        color_continuous_scale="Reds",
        text="Missing Count",
    )
    fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=320)
    st.plotly_chart(fig, use_container_width=True)


def _render_data_preview(df: pd.DataFrame) -> None:
    with st.expander("Raw data preview", expanded=False):
        n = st.slider("Rows to display", min_value=5, max_value=100, value=10, step=5)
        st.dataframe(df.head(n), use_container_width=True)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fmt(value) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
        # Use integer formatting if value is a whole number
        if f == int(f) and abs(f) < 1e10:
            return f"{int(f):,}"
        return f"{f:,.4f}"
    except (TypeError, ValueError):
        return str(value)
