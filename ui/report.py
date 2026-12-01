"""
report.py — AI Report Generation & Export
Phase 9 — DataPilot v0.9.0

Provides a polished Streamlit page for generating, previewing,
and downloading the AI Data Science report.
"""
from __future__ import annotations

import hashlib
import json

import streamlit as st

from modules.evidence import build_evidence_package, get_session_from_state
from modules.genai import is_configured
from modules.report_generator import (
    generate_report,
    is_pdf_available,
    is_chart_available,
)


# ── Cache key helpers ─────────────────────────────────────────────────────────

def _evidence_hash() -> str:
    """Lightweight hash over analysis-state keys to detect when evidence changes."""
    keys = sorted(
        k for k in st.session_state
        if k in {"profile", "quality_results", "eda_results", "stats_results",
                 "ml_results", "filename"}
        and st.session_state[k] is not None
    )
    return hashlib.md5("|".join(keys).encode()).hexdigest()


def _get_or_build_package() -> dict:
    """Return the cached evidence package, rebuilding only if analysis state changed."""
    current_hash = _evidence_hash()
    cached       = st.session_state.get("evidence_package")
    cached_hash  = st.session_state.get("_evidence_hash")

    if cached is None or cached_hash != current_hash:
        with st.spinner("Building evidence package…"):
            session = get_session_from_state(dict(st.session_state))
            package = build_evidence_package(session)
        st.session_state["evidence_package"] = package
        st.session_state["_evidence_hash"]   = current_hash
        # Invalidate cached report when evidence changes
        st.session_state.pop("report_result", None)
        return package
    return cached


# ══════════════════════════════════════════════════════════════════════════════
# Main render function
# ══════════════════════════════════════════════════════════════════════════════

def render() -> None:
    st.header("📄 Report")
    st.caption(
        "Generate a complete AI Data Science report from verified analysis results. "
        "All numerical facts originate from the Evidence Layer — never from the AI."
    )

    # ── Guard: require dataset ────────────────────────────────────────────
    if st.session_state.get("df") is None or st.session_state.get("profile") is None:
        st.info(
            "No dataset loaded. "
            "Go to **Dataset Overview** and upload a dataset first."
        )
        return

    # ── Guard: require at least one analysis ─────────────────────────────
    has_analysis = any(
        st.session_state.get(k)
        for k in ("quality_results", "eda_results", "stats_results", "ml_results")
    )
    if not has_analysis:
        st.warning(
            "Run at least one analysis phase (**Exploration**, **Statistics**, or **ML Lab**) "
            "before generating a report."
        )
        return

    package = _get_or_build_package()

    # ── AI status banner ──────────────────────────────────────────────────
    if is_configured():
        st.success(
            "Local Ollama GenAI configured — report will include AI-generated executive summary "
            "and conclusion grounded in verified evidence."
        )
    else:
        st.info(
            "Local Ollama GenAI not configured — report will be generated with deterministic sections only. "
            "Set `OLLAMA_HOST` and `OLLAMA_MODEL` in `.env` to enable AI narrative sections."
        )

    # ── Capability indicators ─────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Evidence Items", len(package.get("all_items", [])))
    col_b.metric("Charts", "✓" if is_chart_available() else "✗ (matplotlib missing)")
    col_c.metric("PDF Export", "✓" if is_pdf_available() else "✗ (reportlab missing)")

    st.divider()

    # ── Generate button ───────────────────────────────────────────────────
    report_result: dict | None = st.session_state.get("report_result")
    report_hash:   str | None  = st.session_state.get("_report_hash")
    current_hash   = _evidence_hash()

    # Invalidate if evidence changed since last generation
    if report_result and report_hash != current_hash:
        report_result = None

    col_gen, col_regen = st.columns([2, 1])
    with col_gen:
        generate_btn = st.button(
            "✨ Generate Report",
            type="primary",
            disabled=(report_result is not None),
            help="Generate the AI Data Science report from the current analysis.",
        )
    with col_regen:
        if report_result is not None:
            regen_btn = st.button(
                "🔄 Regenerate",
                help="Re-generate the report (will make a new AI call if configured).",
            )
            if regen_btn:
                st.session_state.pop("report_result", None)
                st.rerun()

    if generate_btn:
        with st.spinner("Generating report… this may take a moment if AI is enabled."):
            result = generate_report(package, use_ai=is_configured())
        st.session_state["report_result"] = result
        st.session_state["_report_hash"]  = current_hash
        st.rerun()

    if report_result is None:
        _render_empty_state()
        return

    # ── Report is ready ───────────────────────────────────────────────────
    _render_report_ready(report_result, package)


def _render_empty_state() -> None:
    st.markdown(
        """
        ### How the report works

        1. DataPilot compiles all verified analysis results into an Evidence Package.
        2. Deterministic sections (dataset overview, statistics, ML results) are built from evidence — no AI.
        3. If local Ollama GenAI is configured, one bounded AI call generates the executive summary and conclusion.
        4. All numerical values in the report come from Python-computed evidence.
        5. The report is available as **Markdown**, **HTML**, and **PDF**.

        Click **Generate Report** above to begin.
        """
    )


def _render_report_ready(result: dict, package: dict) -> None:
    """Render the report preview and download section."""
    error    = result.get("error")
    ai_used  = result.get("ai_used", False)
    pdf_avail = result.get("pdf_available", False)
    n_cited  = len(result.get("evidence_ids", []))
    n_invalid = len(result.get("invalid_ids", []))

    # Status banner
    if ai_used:
        st.success(
            f"Report generated with AI-enhanced narrative. "
            f"{n_cited} evidence items cited."
        )
    else:
        st.success(
            f"Report generated (deterministic sections only). "
            f"{n_cited} evidence items cited."
        )

    if error:
        st.warning(f"AI narrative unavailable: {error}. Deterministic sections are complete.")

    if n_invalid > 0:
        inv_ids = ", ".join(result.get("invalid_ids", []))
        st.caption(f"⚠️ {n_invalid} unverified AI reference(s) removed: {inv_ids}")

    # ── Download buttons ──────────────────────────────────────────────────
    st.subheader("Export Report")
    dname    = package.get("metadata", {}).get("dataset_name", "dataset")
    analysis_id = package.get("analysis_id", "")
    base_name = f"datapilot_report_{dname}_{analysis_id}"

    dl_cols = st.columns(3 if pdf_avail else 2)

    dl_cols[0].download_button(
        label="📄 Download Markdown",
        data=result.get("markdown", ""),
        file_name=f"{base_name}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    dl_cols[1].download_button(
        label="🌐 Download HTML",
        data=result.get("html", ""),
        file_name=f"{base_name}.html",
        mime="text/html",
        use_container_width=True,
    )

    if pdf_avail and result.get("pdf"):
        dl_cols[2].download_button(
            label="📕 Download PDF",
            data=result["pdf"],
            file_name=f"{base_name}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    elif not pdf_avail:
        st.caption("PDF export unavailable (reportlab not installed).")

    st.divider()

    # ── Report preview ─────────────────────────────────────────────────────
    st.subheader("Report Preview")

    sections = result.get("sections", {})
    section_order = [
        ("executive_summary",    "Executive Summary"),
        ("dataset_overview",     "1. Dataset Overview"),
        ("data_quality",         "2. Data Quality Assessment"),
        ("eda_findings",         "3. Exploratory Data Analysis"),
        ("statistical_analysis", "4. Statistical Analysis"),
        ("machine_learning",     "5. Machine Learning Analysis"),
        ("feature_importance",   "6. Feature Importance"),
        ("limitations",          "7. Limitations"),
        ("conclusion",           "8. Conclusion"),
        ("evidence_references",  "Evidence References"),
    ]

    for sec_id, title in section_order:
        sec     = sections.get(sec_id, {})
        content = (sec.get("content_md") or "").strip()
        available = sec.get("available", False)
        ai_gen    = sec.get("ai_generated", False)

        status_icon = "✅" if available else "⬜"
        ai_tag      = " *(AI)*" if ai_gen else ""
        label       = f"{status_icon} {title}{ai_tag}"

        with st.expander(label, expanded=(sec_id == "executive_summary")):
            if not available or not content:
                st.info("No data available for this section.")
            else:
                if ai_gen:
                    st.caption("AI-generated section, grounded in verified evidence.")
                st.markdown(content)

                ev_ids = sec.get("evidence_ids", [])
                if ev_ids:
                    st.caption(f"Evidence: {', '.join(f'`{e}`' for e in ev_ids[:10])}"
                               + (" …" if len(ev_ids) > 10 else ""))

    # ── Raw Markdown preview ──────────────────────────────────────────────
    with st.expander("📋 Raw Markdown", expanded=False):
        md_text = result.get("markdown", "")
        st.text_area(
            "Markdown content",
            value=md_text[:5000] + ("\n\n[... truncated for preview ...]" if len(md_text) > 5000 else ""),
            height=300,
            label_visibility="collapsed",
        )
