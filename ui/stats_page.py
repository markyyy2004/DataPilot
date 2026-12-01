"""
stats_page.py — Statistical Analysis Page

Reads df and profile from st.session_state.
Caches auto-analysis results under 'stats_results'.

Tabs
----
1. ⚙️  Settings & Overview
2. 🔗  Correlation Tests
3. 📋  Chi-Square Tests
4. ⚖️  T-Tests
5. 📊  ANOVA
6. 🔍  Automatic Findings
"""

import io
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.statistics import (
    DEFAULT_ALPHA,
    auto_statistical_analysis,
    pearson_correlation,
    run_chi_square,
    run_ttest,
    run_anova,
    spearman_correlation,
)

_CHART_H = 380


def render() -> None:
    st.header("📈 Statistical Analysis")

    df: pd.DataFrame | None = st.session_state.get("df")
    profile: dict | None = st.session_state.get("profile")

    if df is None or profile is None:
        st.warning("No dataset loaded. Go to **Dataset Overview** to upload a file.")
        return

    # ── Significance level (global for this page) ─────────────────────────
    alpha = _alpha_selector()

    # ── Compute / retrieve auto-analysis ──────────────────────────────────
    cache_key = f"{st.session_state.get('filename', '')}_{alpha}"
    if st.session_state.get("stats_cache_key") != cache_key:
        with st.spinner("Running statistical tests…"):
            stats_results = auto_statistical_analysis(df, profile, alpha)
        st.session_state["stats_results"] = stats_results
        st.session_state["stats_cache_key"] = cache_key
    else:
        stats_results = st.session_state["stats_results"]

    # ── Tabs ──────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "⚙️ Overview",
        "🔗 Correlation",
        "📋 Chi-Square",
        "⚖️ T-Test",
        "📊 ANOVA",
        "🔍 Findings",
    ])

    with tabs[0]:
        _tab_overview(df, profile, stats_results, alpha)
    with tabs[1]:
        _tab_correlation(df, profile, stats_results, alpha)
    with tabs[2]:
        _tab_chi_square(df, profile, stats_results, alpha)
    with tabs[3]:
        _tab_ttest(df, profile, stats_results, alpha)
    with tabs[4]:
        _tab_anova(df, profile, stats_results, alpha)
    with tabs[5]:
        _tab_findings(stats_results, alpha)


# ── Alpha selector (sidebar or inline) ───────────────────────────────────────

def _alpha_selector() -> float:
    with st.expander("⚙️ Significance level (α)", expanded=False):
        alpha = st.select_slider(
            "Significance threshold α",
            options=[0.001, 0.01, 0.05, 0.10],
            value=DEFAULT_ALPHA,
            help="Results with p < α are considered statistically significant.",
        )
        st.caption(
            f"Current α = **{alpha}**.  A lower α reduces false positives but "
            "increases the chance of missing real effects.  α = 0.05 is conventional."
        )
    return float(alpha)


# ── Tab: Overview ─────────────────────────────────────────────────────────────

def _tab_overview(df, profile, stats_results, alpha) -> None:
    st.subheader("Statistical Analysis Summary")

    num_cols = profile.get("numerical_cols", [])
    cat_cols = profile.get("categorical_cols", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Numerical Columns", len(num_cols))
    c2.metric("Categorical Columns", len(cat_cols))
    n_tests = stats_results.get("n_tests", 0)
    c3.metric("Tests Performed", n_tests)
    correction = stats_results.get("correction")
    c4.metric("Correction Applied", correction.capitalize() if correction else "None")

    st.divider()

    # Count significant results
    all_tests = (
        stats_results.get("pearson", [])
        + stats_results.get("spearman", [])
        + stats_results.get("chi_square", [])
        + stats_results.get("ttest", [])
        + stats_results.get("anova", [])
    )
    valid = [r for r in all_tests if not r.get("error")]
    sig_raw = sum(1 for r in valid if r.get("significant"))
    sig_corr = sum(1 for r in valid
                   if r.get("significant_corrected") is not None
                   and r.get("significant_corrected"))

    c5, c6 = st.columns(2)
    c5.metric("Significant (raw p)", sig_raw)
    c6.metric("Significant (corrected)", sig_corr if correction else "—")

    if correction:
        st.info(
            f"**{correction.capitalize()} correction** was applied across "
            f"{n_tests} tests.  Corrected p-values are shown alongside raw values. "
            "Treat corrected results as the primary indication of significance."
        )

    if not num_cols and not cat_cols:
        st.warning("No suitable columns found for statistical testing.")
        return

    # Test applicability table
    st.subheader("Applicable Tests")
    rows = []
    if len(num_cols) >= 2:
        rows.append({"Test": "Pearson Correlation", "Applicable": "Yes",
                     "Pairs": len(stats_results.get("pearson", []))})
        rows.append({"Test": "Spearman Correlation", "Applicable": "Yes",
                     "Pairs": len(stats_results.get("spearman", []))})
    else:
        rows.append({"Test": "Pearson / Spearman", "Applicable": "No (< 2 numerical cols)", "Pairs": 0})

    if len(cat_cols) >= 2:
        rows.append({"Test": "Chi-Square", "Applicable": "Yes",
                     "Pairs": len(stats_results.get("chi_square", []))})
    else:
        rows.append({"Test": "Chi-Square", "Applicable": "No (< 2 categorical cols)", "Pairs": 0})

    rows.append({"Test": "T-Test", "Applicable": "Yes" if stats_results.get("ttest") else "No",
                 "Pairs": len(stats_results.get("ttest", []))})
    rows.append({"Test": "ANOVA", "Applicable": "Yes" if stats_results.get("anova") else "No",
                 "Pairs": len(stats_results.get("anova", []))})

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Download full results as JSON
    if valid:
        json_bytes = json.dumps(all_tests, indent=2, default=str).encode()
        st.download_button(
            "⬇️ Download all test results (JSON)",
            data=json_bytes,
            file_name="datapilot_stats_results.json",
            mime="application/json",
        )


# ── Tab: Correlation ──────────────────────────────────────────────────────────

def _tab_correlation(df, profile, stats_results, alpha) -> None:
    st.subheader("Correlation Tests")
    num_cols = profile.get("numerical_cols", [])

    if len(num_cols) < 2:
        st.info("At least 2 numerical columns are required for correlation tests.")
        return

    sub = st.tabs(["Auto Results", "Manual Test"])

    with sub[0]:
        _render_corr_auto(stats_results, alpha)

    with sub[1]:
        _render_corr_manual(df, num_cols, alpha)


def _render_corr_auto(stats_results, alpha) -> None:
    for method, label in [("pearson", "Pearson"), ("spearman", "Spearman")]:
        results = [r for r in stats_results.get(method, []) if not r.get("error")]
        errors = [r for r in stats_results.get(method, []) if r.get("error")]

        st.markdown(f"#### {label} Correlation")
        if not results:
            st.info(f"No {label} results available.")
            if errors:
                with st.expander("Errors"):
                    for e in errors:
                        st.warning(f"{e['variable_1']} × {e['variable_2']}: {e['error']}")
            continue

        rows = _corr_table_rows(results, alpha)
        _styled_results_table(rows)

        if errors:
            with st.expander(f"{len(errors)} pair(s) skipped"):
                for e in errors:
                    st.warning(f"{e['variable_1']} × {e['variable_2']}: {e['error']}")
        st.divider()


def _render_corr_manual(df, num_cols, alpha) -> None:
    st.markdown("#### Run a specific correlation test")
    c1, c2, c3 = st.columns(3)
    col_a = c1.selectbox("Variable 1", num_cols, key="mcorr_a")
    col_b = c2.selectbox("Variable 2", [c for c in num_cols if c != col_a], key="mcorr_b")
    method = c3.radio("Method", ["pearson", "spearman"], key="mcorr_method", horizontal=True)

    if st.button("Run Test", key="mcorr_run"):
        fn = pearson_correlation if method == "pearson" else spearman_correlation
        r = fn(df, col_a, col_b, alpha)
        _render_single_result(r, alpha)

        if not r.get("error"):
            # Scatter with regression line
            paired = df[[col_a, col_b]].apply(pd.to_numeric, errors="coerce").dropna()
            fig = px.scatter(paired, x=col_a, y=col_b,
                             trendline="ols",
                             title=f"{col_a} vs {col_b}",
                             opacity=0.6,
                             color_discrete_sequence=["#4C78A8"],
                             height=_CHART_H)
            fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)


# ── Tab: Chi-Square ───────────────────────────────────────────────────────────

def _tab_chi_square(df, profile, stats_results, alpha) -> None:
    st.subheader("Chi-Square Tests of Independence")
    cat_cols = profile.get("categorical_cols", [])

    if len(cat_cols) < 2:
        st.info("At least 2 categorical columns are required for Chi-Square tests.")
        return

    sub = st.tabs(["Auto Results", "Manual Test"])

    with sub[0]:
        results = [r for r in stats_results.get("chi_square", []) if not r.get("error")]
        errors  = [r for r in stats_results.get("chi_square", []) if r.get("error")]

        if not results and not errors:
            st.info("No Chi-Square tests were run (need ≥ 2 categorical column pairs).")
        else:
            if results:
                rows = []
                for r in results:
                    sig = r.get("significant_corrected") if r.get("significant_corrected") is not None \
                          else r.get("significant")
                    rows.append({
                        "Variable 1":  r["variable_1"],
                        "Variable 2":  r["variable_2"],
                        "χ²":          _fmt(r.get("statistic")),
                        "df":          r.get("degrees_of_freedom", "—"),
                        "p-value":     _fmt_p(r.get("p_value")),
                        "p (corrected)": _fmt_p(r.get("p_value_corrected")),
                        "n":           r.get("sample_size", "—"),
                        "Significant": "✅ Yes" if sig else "❌ No",
                        "Freq OK":     "✅" if r.get("expected_freq_ok") else "⚠️",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            for e in errors:
                st.warning(f"{e['variable_1']} × {e['variable_2']}: {e.get('error')}")

    with sub[1]:
        _render_chi2_manual(df, cat_cols, alpha)


def _render_chi2_manual(df, cat_cols, alpha) -> None:
    st.markdown("#### Run a specific Chi-Square test")
    c1, c2 = st.columns(2)
    col_a = c1.selectbox("Variable 1", cat_cols, key="mchi_a")
    col_b = c2.selectbox("Variable 2", [c for c in cat_cols if c != col_a], key="mchi_b")

    if st.button("Run Test", key="mchi_run"):
        r = run_chi_square(df, col_a, col_b, alpha)
        _render_single_result(r, alpha)

        if not r.get("error"):
            # Contingency heatmap
            ct = pd.crosstab(df[col_a].astype(str), df[col_b].astype(str))
            if ct.shape[0] <= 30 and ct.shape[1] <= 30:
                fig = px.imshow(ct, text_auto=True,
                                title=f"Contingency Table: {col_a} × {col_b}",
                                color_continuous_scale="Blues",
                                height=max(300, ct.shape[0] * 30 + 80))
                fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
                st.plotly_chart(fig, use_container_width=True)


# ── Tab: T-Test ───────────────────────────────────────────────────────────────

def _tab_ttest(df, profile, stats_results, alpha) -> None:
    st.subheader("Independent Samples T-Tests")
    num_cols = profile.get("numerical_cols", [])
    cat_cols = profile.get("categorical_cols", [])

    if not num_cols or not cat_cols:
        st.info("Need at least one numerical and one categorical column.")
        return

    sub = st.tabs(["Auto Results", "Manual Test"])

    with sub[0]:
        results = [r for r in stats_results.get("ttest", []) if not r.get("error")]
        errors  = [r for r in stats_results.get("ttest", []) if r.get("error")]

        if not results and not errors:
            st.info("No t-tests were run (need a categorical column with exactly 2 groups).")
        else:
            if results:
                rows = _group_test_rows(results, alpha)
                _styled_results_table(rows)
            for e in errors:
                st.warning(f"{e['variable_1']} / {e['variable_2']}: {e.get('error')}")

    with sub[1]:
        _render_ttest_manual(df, num_cols, cat_cols, alpha)


def _render_ttest_manual(df, num_cols, cat_cols, alpha) -> None:
    st.markdown("#### Run a specific t-test")
    c1, c2 = st.columns(2)
    num_col = c1.selectbox("Numerical variable", num_cols, key="mtt_num")
    grp_col = c2.selectbox("Grouping variable (categorical)", cat_cols, key="mtt_grp")

    if st.button("Run Test", key="mtt_run"):
        r = run_ttest(df, num_col, grp_col, alpha)
        _render_single_result(r, alpha)

        if not r.get("error"):
            fig = px.box(df, x=grp_col, y=num_col,
                         title=f"{num_col} by {grp_col}",
                         color=grp_col,
                         height=_CHART_H)
            fig.update_layout(margin=dict(t=50, b=0, l=0, r=0), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


# ── Tab: ANOVA ────────────────────────────────────────────────────────────────

def _tab_anova(df, profile, stats_results, alpha) -> None:
    st.subheader("One-Way ANOVA")
    num_cols = profile.get("numerical_cols", [])
    cat_cols = profile.get("categorical_cols", [])

    if not num_cols or not cat_cols:
        st.info("Need at least one numerical and one categorical column.")
        return

    sub = st.tabs(["Auto Results", "Manual Test"])

    with sub[0]:
        results = [r for r in stats_results.get("anova", []) if not r.get("error")]
        errors  = [r for r in stats_results.get("anova", []) if r.get("error")]

        if not results and not errors:
            st.info("No ANOVA tests were run (need a categorical column with ≥ 3 groups).")
        else:
            if results:
                rows = _group_test_rows(results, alpha)
                _styled_results_table(rows)
            for e in errors:
                st.warning(f"{e['variable_1']} / {e['variable_2']}: {e.get('error')}")

    with sub[1]:
        _render_anova_manual(df, num_cols, cat_cols, alpha)


def _render_anova_manual(df, num_cols, cat_cols, alpha) -> None:
    st.markdown("#### Run a specific ANOVA")
    c1, c2 = st.columns(2)
    num_col = c1.selectbox("Numerical variable", num_cols, key="manova_num")
    grp_col = c2.selectbox("Grouping variable (categorical)", cat_cols, key="manova_grp")

    if st.button("Run Test", key="manova_run"):
        r = run_anova(df, num_col, grp_col, alpha)
        _render_single_result(r, alpha)

        if not r.get("error"):
            # Group means bar + box
            c1, c2 = st.columns(2)
            gm = r.get("group_means", {})
            gm_df = pd.DataFrame({"Group": list(gm.keys()), "Mean": list(gm.values())})
            with c1:
                fig = px.bar(gm_df, x="Group", y="Mean",
                             title=f"Group Means: {num_col} by {grp_col}",
                             color="Group",
                             height=_CHART_H)
                fig.update_layout(margin=dict(t=50, b=0, l=0, r=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                fig2 = px.box(df, x=grp_col, y=num_col,
                              title=f"Distributions: {num_col} by {grp_col}",
                              color=grp_col,
                              height=_CHART_H)
                fig2.update_layout(margin=dict(t=50, b=0, l=0, r=0), showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)


# ── Tab: Findings ─────────────────────────────────────────────────────────────

def _tab_findings(stats_results, alpha) -> None:
    st.subheader("Automatic Statistical Findings")
    st.caption(
        "Results based entirely on computed statistics. "
        "Statistical significance does not imply causation."
    )

    findings = stats_results.get("findings", [])
    correction = stats_results.get("correction")
    n_tests = stats_results.get("n_tests", 0)

    if correction:
        st.info(
            f"**{correction.capitalize()} correction** applied across {n_tests} tests. "
            "Findings below reflect corrected significance."
        )

    if not findings:
        st.success("No statistically significant results were found at this significance level.")
        return

    strong = [f for f in findings if f.get("severity") == "strong"]
    others = [f for f in findings if f.get("severity") != "strong"]

    if strong:
        st.markdown("#### Strong Associations")
        for f in strong:
            st.success(f"**{_type_label(f['type'])}** — {f['message']}")

    if others:
        st.markdown("#### Significant Results")
        for f in others:
            st.info(f"**{_type_label(f['type'])}** — {f['message']}")

    # Evidence payload
    with st.expander("Evidence Layer payload"):
        st.json(findings)

    # Download findings
    findings_bytes = json.dumps(findings, indent=2, default=str).encode()
    st.download_button(
        "⬇️ Download findings (JSON)",
        data=findings_bytes,
        file_name="datapilot_stats_findings.json",
        mime="application/json",
    )


# ── Shared renderers ──────────────────────────────────────────────────────────

def _render_single_result(r: dict, alpha: float) -> None:
    """Render a single test result card."""
    if r.get("error"):
        st.error(f"Test failed: {r['error']}")
        for w in r.get("warnings", []):
            st.warning(w)
        return

    sig = r.get("significant_corrected") if r.get("significant_corrected") is not None \
          else r.get("significant")

    if sig:
        st.success(f"**Significant** (α = {alpha}) — {r['interpretation']}")
    else:
        st.info(f"**Not significant** (α = {alpha}) — {r['interpretation']}")

    # Key metrics
    stat_label = {"pearson": "r", "spearman": "ρ",
                  "chi_square": "χ²", "ttest": "t", "anova": "F"}.get(r["test"], "stat")
    cols = st.columns(4)
    cols[0].metric(stat_label, _fmt(r.get("statistic")))
    cols[1].metric("p-value (raw)", _fmt_p(r.get("p_value")))
    cols[2].metric("p (corrected)", _fmt_p(r.get("p_value_corrected")))
    cols[3].metric("n", r.get("sample_size", "—"))

    with st.expander("Assumptions & Warnings"):
        for a in r.get("assumptions", []):
            st.markdown(f"- {a}")
        for w in r.get("warnings", []):
            st.warning(w)
        st.caption(f"**Limitation:** {r.get('limitations', '')}")


def _corr_table_rows(results: list[dict], alpha: float) -> list[dict]:
    rows = []
    for r in results:
        sig = r.get("significant_corrected") if r.get("significant_corrected") is not None \
              else r.get("significant")
        rows.append({
            "Variable 1":      r["variable_1"],
            "Variable 2":      r["variable_2"],
            "r":               _fmt(r.get("coefficient")),
            "p-value":         _fmt_p(r.get("p_value")),
            "p (corrected)":   _fmt_p(r.get("p_value_corrected")),
            "n":               r.get("sample_size", "—"),
            "Significant":     "✅ Yes" if sig else "❌ No",
            "Interpretation":  _truncate(r.get("interpretation", ""), 60),
        })
    return rows


def _group_test_rows(results: list[dict], alpha: float) -> list[dict]:
    rows = []
    for r in results:
        sig = r.get("significant_corrected") if r.get("significant_corrected") is not None \
              else r.get("significant")
        stat_label = "t" if r["test"] == "ttest" else "F"
        rows.append({
            "Measure":       r["variable_1"],
            "Groups by":     r["variable_2"],
            stat_label:      _fmt(r.get("statistic")),
            "p-value":       _fmt_p(r.get("p_value")),
            "p (corrected)": _fmt_p(r.get("p_value_corrected")),
            "n":             r.get("sample_size", "—"),
            "Significant":   "✅ Yes" if sig else "❌ No",
        })
    return rows


def _styled_results_table(rows: list[dict]) -> None:
    if not rows:
        return
    df_display = pd.DataFrame(rows)
    st.dataframe(df_display, use_container_width=True, hide_index=True)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fmt(value) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
        return f"{f:.4f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_p(value) -> str:
    """Format a p-value with appropriate precision."""
    if value is None:
        return "—"
    try:
        p = float(value)
        if p < 0.0001:
            return f"{p:.2e}"
        return f"{p:.4f}"
    except (TypeError, ValueError):
        return str(value)


def _truncate(s: str, max_len: int) -> str:
    return s if len(s) <= max_len else s[:max_len - 3] + "..."


def _type_label(t: str) -> str:
    return t.replace("_", " ").title()
