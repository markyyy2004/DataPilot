"""
exploration.py — EDA and Visualisation Page

Reads df, profile, and eda_results from st.session_state.
Caches EDA results under the key 'eda_results' so they are not recomputed
on every widget interaction.

Tabs
----
1. ⚕️  Data Quality
2. 📈  Numerical Analysis
3. 📊  Categorical Analysis
4. 🔥  Correlation
5. 🔍  Relationship Explorer
6. 📦  Grouped Analysis
7. 💡  Automatic Findings
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.cleaner import detect_issues, clean_dataset
from modules.eda import (
    run_eda,
    numerical_summary,
    categorical_summary,
    analyze_relationship,
    grouped_stats,
    HIGH_CARDINALITY_THRESHOLD,
)

# How many categories to show before truncating bar charts
_MAX_BAR_CATS = 25
_CHART_HEIGHT = 380


def render() -> None:
    st.header("🔍 Exploration")

    df: pd.DataFrame | None = st.session_state.get("df")
    profile: dict | None = st.session_state.get("profile")

    if df is None or profile is None:
        st.warning("No dataset loaded. Go to **Dataset Overview** to upload a file.")
        return

    # ── Compute / retrieve EDA results ────────────────────────────────────
    cache_key = st.session_state.get("filename", "")
    if st.session_state.get("eda_cache_key") != cache_key:
        with st.spinner("Running EDA…"):
            eda = run_eda(df, profile)
            quality = detect_issues(df)
        st.session_state["eda_results"] = eda
        st.session_state["quality_results"] = quality
        st.session_state["eda_cache_key"] = cache_key
    else:
        eda = st.session_state["eda_results"]
        quality = st.session_state["quality_results"]

    # ── Tabs ──────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "⚕️ Data Quality",
        "📈 Numerical Analysis",
        "📊 Categorical Analysis",
        "🔥 Correlation",
        "🔍 Relationship Explorer",
        "📦 Grouped Analysis",
        "💡 Automatic Findings",
    ])

    with tabs[0]:
        _tab_quality(df, profile, quality)
    with tabs[1]:
        _tab_numerical(df, profile, eda)
    with tabs[2]:
        _tab_categorical(df, profile, eda)
    with tabs[3]:
        _tab_correlation(eda, profile)
    with tabs[4]:
        _tab_relationship(df, profile)
    with tabs[5]:
        _tab_grouped(df, profile)
    with tabs[6]:
        _tab_insights(eda)


# ── Tab: Data Quality ─────────────────────────────────────────────────────────

def _tab_quality(df: pd.DataFrame, profile: dict, quality: dict) -> None:
    st.subheader("Data Quality Report")

    # Summary chips
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duplicate Rows", f"{quality['duplicate_rows']:,}",
              delta=f"{quality['duplicate_pct']:.1f}%",
              delta_color="inverse" if quality["duplicate_rows"] > 0 else "off")
    c2.metric("Constant Columns", len(quality["constant_cols"]))
    c3.metric("Missing Cells",
              f"{quality['missing']['total_missing']:,}",
              delta=f"{quality['missing']['total_pct']:.1f}%",
              delta_color="inverse" if quality["missing"]["total_missing"] > 0 else "off")
    c4.metric("High-Cardinality Cols", len(quality["high_cardinality_cols"]))

    # Issues list
    st.subheader("Issues Detected")
    issues = quality["issues"]
    if not issues:
        st.success("No data quality issues found.")
    else:
        for issue in issues:
            sev = issue["severity"]
            if sev == "error":
                st.error(f"**{issue['type'].replace('_', ' ').title()}** — {issue['message']}")
            elif sev == "warning":
                st.warning(f"**{issue['type'].replace('_', ' ').title()}** — {issue['message']}")
            else:
                st.info(issue["message"])

    # Missing values bar chart
    by_col = quality["missing"]["by_column"]
    cols_missing = {c: v for c, v in by_col.items() if v["count"] > 0}
    if cols_missing:
        st.subheader("Missing Values by Column")
        miss_df = pd.DataFrame([
            {"Column": c, "Missing Count": v["count"], "Missing %": v["pct"]}
            for c, v in cols_missing.items()
        ]).sort_values("Missing Count", ascending=False)
        fig = px.bar(miss_df, x="Column", y="Missing %",
                     color="Missing %", color_continuous_scale="Reds",
                     text="Missing Count", height=_CHART_HEIGHT)
        fig.update_layout(margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    # Quick-clean panel
    with st.expander("Apply Quick Cleaning"):
        strategy: dict = {"missing": {}}
        drop_dups = st.checkbox(
            f"Drop {quality['duplicate_rows']:,} duplicate row(s)",
            value=False,
            disabled=quality["duplicate_rows"] == 0,
        )
        strategy["drop_duplicates"] = drop_dups

        cols_with_missing = [c for c, v in by_col.items() if v["count"] > 0]
        if cols_with_missing:
            st.markdown("**Handle missing values:**")
            for col in cols_with_missing:
                info = profile["columns"].get(col, {})
                kind = info.get("kind", "categorical")
                options = (["(keep as-is)", "drop_rows", "mode", "ffill", "bfill"]
                           if kind != "numerical"
                           else ["(keep as-is)", "drop_rows", "mean", "median", "mode"])
                choice = st.selectbox(
                    f"'{col}' ({by_col[col]['pct']:.1f}% missing)",
                    options,
                    key=f"clean_{col}",
                )
                if choice != "(keep as-is)":
                    strategy["missing"][col] = choice

        if st.button("Apply Cleaning", type="primary"):
            cleaned_df = clean_dataset(df, strategy)
            st.session_state["df"] = cleaned_df
            st.session_state["eda_cache_key"] = None  # invalidate cache
            st.success(
                f"Cleaning applied. Dataset now has "
                f"{len(cleaned_df):,} rows × {len(cleaned_df.columns)} columns."
            )
            st.rerun()


# ── Tab: Numerical Analysis ───────────────────────────────────────────────────

def _tab_numerical(df: pd.DataFrame, profile: dict, eda: dict) -> None:
    st.subheader("Numerical Analysis")
    numerical_cols = profile.get("numerical_cols", [])

    if not numerical_cols:
        st.info("No numerical columns detected in this dataset.")
        return

    num_results = eda.get("numerical", {})
    if not num_results:
        st.info("Insufficient data for numerical analysis.")
        return

    # Stats summary table
    rows = []
    for col, s in num_results.items():
        rows.append({
            "Column":    col,
            "Mean":      _fmt(s.get("mean")),
            "Median":    _fmt(s.get("median")),
            "Std Dev":   _fmt(s.get("std")),
            "Min":       _fmt(s.get("min")),
            "Max":       _fmt(s.get("max")),
            "Q1":        _fmt(s.get("q1")),
            "Q3":        _fmt(s.get("q3")),
            "IQR":       _fmt(s.get("iqr")),
            "Skewness":  _fmt(s.get("skewness")),
            "Outliers":  f"{s.get('outlier_count', 0)} ({s.get('outlier_pct', 0):.1f}%)",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Per-column drill-down
    st.subheader("Column Visualisation")
    col_select = st.selectbox("Select column", list(num_results.keys()),
                               key="num_col_select")
    if col_select:
        series = pd.to_numeric(df[col_select], errors="coerce").dropna()
        s = num_results[col_select]
        c1, c2 = st.columns(2)

        with c1:
            fig = px.histogram(
                series, x=col_select,
                title=f"Distribution — {col_select}",
                nbins=min(50, max(10, len(series) // 10)),
                color_discrete_sequence=["#4C78A8"],
                height=_CHART_HEIGHT,
            )
            fig.add_vline(x=s["mean"], line_dash="dash", line_color="red",
                          annotation_text="Mean")
            fig.add_vline(x=s["median"], line_dash="dot", line_color="green",
                          annotation_text="Median")
            fig.update_layout(margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.box(
                df, y=col_select,
                title=f"Box Plot — {col_select}",
                color_discrete_sequence=["#4C78A8"],
                height=_CHART_HEIGHT,
            )
            fig2.update_layout(margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig2, use_container_width=True)

        # Quick stats inline
        metrics = st.columns(5)
        metrics[0].metric("Mean",    _fmt(s.get("mean")))
        metrics[1].metric("Median",  _fmt(s.get("median")))
        metrics[2].metric("Std Dev", _fmt(s.get("std")))
        metrics[3].metric("Skewness", _fmt(s.get("skewness")))
        metrics[4].metric("Outliers", f"{s.get('outlier_count',0)}")


# ── Tab: Categorical Analysis ─────────────────────────────────────────────────

def _tab_categorical(df: pd.DataFrame, profile: dict, eda: dict) -> None:
    st.subheader("Categorical Analysis")
    cat_cols = profile.get("categorical_cols", [])

    if not cat_cols:
        st.info("No categorical columns detected in this dataset.")
        return

    cat_results = eda.get("categorical", {})
    if not cat_results:
        st.info("Insufficient data for categorical analysis.")
        return

    # Summary table
    rows = []
    for col, s in cat_results.items():
        rows.append({
            "Column":          col,
            "Unique Values":   s["unique_count"],
            "Top Value":       s["top_value"],
            "Top Value %":     f"{s['top_value_pct']:.1f}%",
            "High Cardinality": "Yes" if s["is_high_cardinality"] else "No",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Per-column drill-down
    st.subheader("Column Visualisation")
    col_select = st.selectbox("Select column", list(cat_results.keys()),
                               key="cat_col_select")
    if col_select:
        s = cat_results[col_select]
        vc = s["value_counts"]
        pct = s["pct_distribution"]

        if s["is_high_cardinality"]:
            st.warning(
                f"'{col_select}' has {s['unique_count']:,} unique values. "
                f"Showing top {_MAX_BAR_CATS}."
            )

        # Truncate to top N for readability
        top_vc = dict(list(vc.items())[:_MAX_BAR_CATS])
        top_pct = {k: pct[k] for k in top_vc if k in pct}

        bar_df = pd.DataFrame({
            "Value": list(top_vc.keys()),
            "Count": list(top_vc.values()),
            "Percentage": [top_pct.get(k, 0.0) for k in top_vc.keys()],
        })

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(
                bar_df, x="Value", y="Count",
                title=f"Value Counts — {col_select}",
                color_discrete_sequence=["#F58518"],
                height=_CHART_HEIGHT,
                text="Count",
            )
            fig.update_layout(margin=dict(t=40, b=0, l=0, r=0),
                              xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.bar(
                bar_df, x="Value", y="Percentage",
                title=f"Percentage Distribution — {col_select}",
                color_discrete_sequence=["#54A24B"],
                height=_CHART_HEIGHT,
                text=bar_df["Percentage"].apply(lambda x: f"{x:.1f}%"),
            )
            fig2.update_layout(margin=dict(t=40, b=0, l=0, r=0),
                               xaxis_tickangle=-35,
                               yaxis_title="Percentage (%)")
            st.plotly_chart(fig2, use_container_width=True)

        metrics = st.columns(3)
        metrics[0].metric("Unique Values",  s["unique_count"])
        metrics[1].metric("Top Value",      s["top_value"])
        metrics[2].metric("Top Value %",    f"{s['top_value_pct']:.1f}%")


# ── Tab: Correlation ──────────────────────────────────────────────────────────

def _tab_correlation(eda: dict, profile: dict) -> None:
    st.subheader("Correlation Analysis")
    num_cols = profile.get("numerical_cols", [])

    if len(num_cols) < 2:
        st.info("At least 2 numerical columns are needed for correlation analysis.")
        return

    corr = eda.get("correlation", {})
    method = st.radio("Correlation method", ["pearson", "spearman"],
                      horizontal=True, key="corr_method")

    method_data = corr.get(method, {})
    matrix = method_data.get("matrix", {})

    if not matrix:
        st.info("Not enough data to compute correlations.")
        return

    # Build matrix DataFrame
    cols_in_matrix = list(matrix.keys())
    mat_df = pd.DataFrame(
        [[matrix[r].get(c) for c in cols_in_matrix] for r in cols_in_matrix],
        index=cols_in_matrix,
        columns=cols_in_matrix,
        dtype=float,
    )

    fig = px.imshow(
        mat_df,
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        title=f"{method.capitalize()} Correlation Matrix",
        text_auto=".2f",
        aspect="auto",
        height=max(350, len(cols_in_matrix) * 45 + 80),
    )
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True)

    # Strong pairs table
    strong = method_data.get("strong_pairs", [])
    if strong:
        st.subheader(f"Notable Associations (|r| ≥ 0.4)")
        pairs_df = pd.DataFrame([
            {
                "Variable 1":      p["variable_1"],
                "Variable 2":      p["variable_2"],
                "Correlation (r)": f"{p['value']:.4f}",
                "Interpretation":  p["interpretation"],
            }
            for p in strong
        ])
        st.dataframe(pairs_df, use_container_width=True, hide_index=True)
    else:
        st.info("No notable correlations (|r| ≥ 0.4) found.")


# ── Tab: Relationship Explorer ────────────────────────────────────────────────

def _tab_relationship(df: pd.DataFrame, profile: dict) -> None:
    st.subheader("Relationship Explorer")

    all_cols = list(df.columns)
    if len(all_cols) < 2:
        st.info("Need at least 2 columns to explore relationships.")
        return

    col_kinds = {
        col: profile["columns"][col]["kind"]
        for col in all_cols
        if col in profile.get("columns", {})
    }

    c1, c2 = st.columns(2)
    x_col = c1.selectbox("X-axis / Group variable", all_cols, key="rel_x")
    y_col = c2.selectbox("Y-axis / Measure variable",
                          [c for c in all_cols if c != x_col], key="rel_y")

    if not x_col or not y_col:
        return

    result = analyze_relationship(df, x_col, y_col, col_kinds)
    plot_type = result.get("plot_type", "unsupported")
    rel_stats = result.get("stats", {})

    if plot_type == "scatter":
        _render_scatter(df, x_col, y_col, rel_stats)
    elif plot_type == "box":
        flipped = result.get("flipped", False)
        cat_col = y_col if flipped else x_col
        num_col = x_col if flipped else y_col
        _render_cat_num_box(df, cat_col, num_col, rel_stats)
    else:
        _render_cat_bar(df, x_col, y_col)

    # Show evidence
    evidence = result.get("evidence", {})
    if evidence:
        with st.expander("Evidence detail"):
            st.json(evidence)


def _render_scatter(df, x_col, y_col, rel_stats):
    r = rel_stats.get("pearson_r")
    p = rel_stats.get("p_value")
    title = f"Scatter: {x_col} vs {y_col}"
    if r is not None:
        title += f"  |  Pearson r = {r:.3f}"
        if p is not None:
            title += f", p = {p:.3g}"
    fig = px.scatter(df, x=x_col, y=y_col, title=title,
                     opacity=0.7, trendline="ols",
                     color_discrete_sequence=["#4C78A8"],
                     height=_CHART_HEIGHT)
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True, key="exp_rel_scatter")
    if r is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Pearson r", f"{r:.4f}")
        if p is not None:
            c2.metric("p-value", f"{p:.4g}")
        c3.metric("Pairs (n)", rel_stats.get("n", "—"))


def _render_cat_num_box(df, cat_col, num_col, rel_stats):
    series_cat = df[cat_col].astype(str)
    unique_cats = series_cat.nunique()
    title = f"Distribution of {num_col} by {cat_col}"
    if unique_cats > _MAX_BAR_CATS:
        st.warning(f"'{cat_col}' has {unique_cats} categories — showing all may be slow.")
    fig = px.box(df, x=cat_col, y=num_col, title=title,
                 color=cat_col,
                 height=_CHART_HEIGHT)
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0),
                      xaxis_tickangle=-30, showlegend=False)
    st.plotly_chart(fig, use_container_width=True, key="exp_rel_box")


def _render_cat_bar(df, x_col, y_col):
    vc = df[x_col].astype(str).value_counts().head(_MAX_BAR_CATS)
    fig = px.bar(x=vc.index, y=vc.values,
                 title=f"Value counts: {x_col}",
                 labels={"x": x_col, "y": "Count"},
                 color_discrete_sequence=["#F58518"],
                 height=_CHART_HEIGHT)
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True, key="exp_rel_cat_bar")
    st.caption(f"Note: both '{x_col}' and '{y_col}' are categorical. Showing value counts of X.")


# ── Tab: Grouped Analysis ─────────────────────────────────────────────────────

def _tab_grouped(df: pd.DataFrame, profile: dict) -> None:
    st.subheader("Grouped Analysis")

    cat_cols = profile.get("categorical_cols", [])
    num_cols = profile.get("numerical_cols", [])

    if not cat_cols:
        st.info("No categorical columns available for grouping.")
        return
    if not num_cols:
        st.info("No numerical columns available to analyse by group.")
        return

    c1, c2 = st.columns(2)
    group_col = c1.selectbox("Group by (categorical)", cat_cols, key="grp_col")
    value_col = c2.selectbox("Measure (numerical)", num_cols, key="grp_val")

    result = grouped_stats(df, group_col, value_col)
    if not result or not result.get("groups"):
        st.info("Not enough data to compute group statistics.")
        return

    groups = result["groups"]
    grp_df = pd.DataFrame(groups)

    # Metrics
    met1, met2, met3 = st.columns(3)
    met1.metric("Groups", len(groups))
    met2.metric("Overall Mean", _fmt(result.get("overall_mean")))
    met3.metric("Overall Std Dev", _fmt(result.get("overall_std")))

    # Stats table
    display_df = grp_df.rename(columns={
        "group": "Group", "count": "Count",
        "mean": "Mean", "median": "Median", "std": "Std Dev",
    })
    display_df["Mean"] = display_df["Mean"].apply(_fmt)
    display_df["Median"] = display_df["Median"].apply(_fmt)
    display_df["Std Dev"] = display_df["Std Dev"].apply(_fmt)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Visualisation
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            grp_df, x="group", y="mean",
            error_y="std",
            title=f"Mean {value_col} by {group_col}",
            labels={"group": group_col, "mean": f"Mean {value_col}"},
            color="group",
            height=_CHART_HEIGHT,
        )
        fig.update_layout(margin=dict(t=50, b=0, l=0, r=0),
                          xaxis_tickangle=-30, showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="exp_grp_mean_bar")

    with c2:
        fig2 = px.box(
            df, x=group_col, y=value_col,
            title=f"Distribution of {value_col} by {group_col}",
            color=group_col,
            height=_CHART_HEIGHT,
        )
        fig2.update_layout(margin=dict(t=50, b=0, l=0, r=0),
                           xaxis_tickangle=-30, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True, key="exp_grp_dist_box")


# ── Tab: Automatic Findings ───────────────────────────────────────────────────

def _tab_insights(eda: dict) -> None:
    st.subheader("Automatic EDA Findings")
    st.caption(
        "These are computed observations, not conclusions. "
        "Association does not imply causation."
    )

    insights = eda.get("insights", [])

    if not insights:
        st.success("No notable patterns automatically detected in this dataset.")
        return

    # Group by severity for display order
    strong   = [i for i in insights if i["severity"] == "strong"]
    warnings = [i for i in insights if i["severity"] == "warning"]
    infos    = [i for i in insights if i["severity"] == "info"]

    if strong:
        st.markdown("#### Notable Associations")
        for item in strong:
            st.success(f"**{_type_label(item['type'])}** — {item['message']}")

    if warnings:
        st.markdown("#### Potential Concerns")
        for item in warnings:
            st.warning(f"**{_type_label(item['type'])}** — {item['message']}")

    if infos:
        st.markdown("#### Observations")
        for item in infos:
            st.info(f"**{_type_label(item['type'])}** — {item['message']}")

    # Evidence dump for Evidence Layer inspection
    with st.expander("Raw evidence objects (Evidence Layer preview)"):
        st.json([i.get("evidence", {}) for i in insights if i.get("evidence")])


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fmt(value) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
        if f == int(f) and abs(f) < 1e9:
            return f"{int(f):,}"
        return f"{f:,.4f}"
    except (TypeError, ValueError):
        return str(value)


def _type_label(t: str) -> str:
    return t.replace("_", " ").title()
