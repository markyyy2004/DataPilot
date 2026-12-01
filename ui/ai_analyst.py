"""
ai_analyst.py — Evidence Inspector & AI Analyst
Phase 8 — Conversational Data Analyst powered by local Ollama (Gemma 3)

Tabs
----
1. 📦  Dataset Evidence
2. 📈  Statistical Evidence
3. 🤖  ML Evidence
4. ⭐  Feature Importance
5. ⚠️  Warnings & Limitations
6. 🔍  Evidence Inspector
7. 🧠  AI Analyst  (Phase 8 — Conversational chat grounded in the Evidence Layer)
"""
from __future__ import annotations

import hashlib
import json
from numbers import Real
from utils.helpers import format_metric_value as _format_metric_value

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.evidence import (
    CATEGORY_DATASET,
    CATEGORY_EDA,
    CATEGORY_FEATURE,
    CATEGORY_ML,
    CATEGORY_QUALITY,
    CATEGORY_STATISTICAL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    build_evidence_package,
    get_session_from_state,
    get_evidence_for_question,
    to_json,
)
from modules.genai import (
    is_configured,
    get_model,
    generate_insights,
    answer_question,
    explain_evidence,
    get_suggested_questions,
    INTENT_OUT_OF_SCOPE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state_hash() -> str:
    """Produce a lightweight hash over the keys present in session_state."""
    keys = sorted(
        k for k in st.session_state
        if k in {"profile", "quality_results", "eda_results", "stats_results", "ml_results", "filename"}
        and st.session_state[k] is not None
    )
    return hashlib.md5("|".join(keys).encode()).hexdigest()


def _severity_color(severity: str) -> str:
    return {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(severity, "⚪")


def _priority_badge(priority: str) -> str:
    return {PRIORITY_HIGH: "🔴 High", PRIORITY_MEDIUM: "🟡 Medium", PRIORITY_LOW: "🟢 Low"}.get(
        priority, priority
    )


# ---------------------------------------------------------------------------
# render()
# ---------------------------------------------------------------------------

def render() -> None:
    st.header("🧠 AI Analyst")
    st.caption(
        "Evidence-grounded analysis powered by local Ollama (Gemma 3) — "
        "all numbers come from verified Python computations."
    )

    # ── Guard: require df and profile ────────────────────────────────────────
    if st.session_state.get("df") is None or st.session_state.get("profile") is None:
        st.info(
            "No dataset loaded yet. "
            "Please go to **Dataset Overview** and upload a dataset first."
        )
        return

    # ── Build / retrieve evidence package ────────────────────────────────────
    current_hash = _state_hash()
    cached = st.session_state.get("evidence_package")
    cached_hash = st.session_state.get("_evidence_hash")

    if cached is None or cached_hash != current_hash:
        with st.spinner("Building evidence package…"):
            session = get_session_from_state(dict(st.session_state))
            package = build_evidence_package(session)
        st.session_state["evidence_package"] = package
        st.session_state["_evidence_hash"] = current_hash
        # Invalidate chat cache when evidence changes
        st.session_state.pop("_chat_evidence_hash", None)
    else:
        package = cached

    all_items = package.get("all_items", [])
    validation = package.get("validation", {})
    n_items = len(all_items)
    n_significant = sum(1 for i in all_items if i.get("significant") is True or i.get("priority") == PRIORITY_HIGH)

    # ── Summary banner ────────────────────────────────────────────────────────
    valid_icon = "✅" if validation.get("valid") else "⚠️"
    st.success(
        f"{valid_icon} **Evidence Package**: {n_items} items — "
        f"{n_significant} significant / high-priority findings"
    )

    # ── 7 Tabs ────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📦 Dataset",
        "📈 Statistical",
        "🤖 ML Evidence",
        "⭐ Feature Importance",
        "⚠️ Warnings",
        "🔍 Evidence Inspector",
        "🧠 AI Analyst",
    ])

    with tabs[0]:
        _render_dataset_tab(package)

    with tabs[1]:
        _render_statistical_tab(package)

    with tabs[2]:
        _render_ml_tab(package)

    with tabs[3]:
        _render_feature_tab(package)

    with tabs[4]:
        _render_warnings_tab(package)

    with tabs[5]:
        _render_inspector_tab(package)

    with tabs[6]:
        _render_ai_analyst_tab(package)


# ---------------------------------------------------------------------------
# Tab renderers (1–6, unchanged from Phase 7)
# ---------------------------------------------------------------------------

def _render_dataset_tab(package: dict) -> None:
    st.subheader("Dataset Summary")
    ds = package.get("dataset_summary", {})

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{ds.get('rows', 0):,}")
    col2.metric("Columns", ds.get("cols", 0))
    missing_pct = ds.get("missing_pct", 0.0) or 0.0
    col3.metric("Missing Cells", f"{ds.get('missing_cells', 0):,}", f"{missing_pct:.1f}%")
    col4.metric("Duplicate Rows", f"{ds.get('duplicate_rows', 0):,}")

    st.divider()

    if st.session_state.get("quality_results"):
        st.subheader("Data Quality Issues")
        dq = package.get("data_quality", {})
        issues = dq.get("issues", [])
        if issues:
            rows_data = []
            for issue in issues:
                sev = issue.get("severity", "info")
                rows_data.append({
                    "Severity": f"{_severity_color(sev)} {sev.capitalize()}",
                    "Type": issue.get("type", ""),
                    "Column": issue.get("column") or "—",
                    "Message": issue.get("message", ""),
                })
            df_issues = pd.DataFrame(rows_data)
            st.dataframe(df_issues, use_container_width=True, hide_index=True)
        else:
            st.success("No data quality issues detected.")
    else:
        st.info("Run **Exploration** to see data quality issues.")

    st.divider()
    st.subheader("Column Summary")
    meta = package.get("metadata", {})
    col_a, col_b, col_c = st.columns(3)
    col_a.markdown(f"**Numerical ({len(meta.get('numerical_cols', []))}):**\n\n" +
                   "\n".join(f"- {c}" for c in meta.get("numerical_cols", [])) or "_none_")
    col_b.markdown(f"**Categorical ({len(meta.get('categorical_cols', []))}):**\n\n" +
                   "\n".join(f"- {c}" for c in meta.get("categorical_cols", [])) or "_none_")
    col_c.markdown(f"**Datetime ({len(meta.get('datetime_cols', []))}):**\n\n" +
                   "\n".join(f"- {c}" for c in meta.get("datetime_cols", [])) or "_none_")


def _render_statistical_tab(package: dict) -> None:
    st.subheader("Statistical Evidence")

    if not st.session_state.get("stats_results"):
        st.info("Run **Statistical Analysis** first to see statistical evidence.")
        return

    stat_items = [i for i in package.get("all_items", []) if i.get("category") == CATEGORY_STATISTICAL]
    if not stat_items:
        st.info("No statistical results found in the evidence package.")
        return

    rows_data = []
    for item in stat_items:
        v1 = item.get("variable_1") or ""
        v2 = item.get("variable_2") or ""
        variables = f"{v1} × {v2}" if v2 else v1
        p_val = item.get("p_value")
        p_str = f"{p_val:.4f}" if p_val is not None else "—"
        sig = item.get("significant")
        sig_str = "✅ Yes" if sig else "❌ No"
        rows_data.append({
            "Priority": _priority_badge(item.get("priority", PRIORITY_MEDIUM)),
            "Test": item.get("test", ""),
            "Variables": variables,
            "Statistic": f"{item.get('statistic', ''):.4f}" if item.get("statistic") is not None else "—",
            "P-Value": p_str,
            "Significant": sig_str,
            "Interpretation": item.get("interpretation", "")[:80] + ("…" if len(item.get("interpretation", "")) > 80 else ""),
        })

    df_stat = pd.DataFrame(rows_data)
    st.dataframe(df_stat, use_container_width=True, hide_index=True)

    stats_meta = st.session_state.get("stats_results", {})
    n_tests = stats_meta.get("n_tests", len(stat_items))
    correction = stats_meta.get("correction") or "none"
    alpha = stats_meta.get("alpha", 0.05)
    st.caption(
        f"Total tests: {n_tests} | Alpha: {alpha} | "
        f"Multiple-comparison correction: {correction}"
    )

    n_sig = sum(1 for i in stat_items if i.get("significant"))
    st.info(f"{n_sig} of {len(stat_items)} tests are statistically significant.")


def _render_ml_tab(package: dict) -> None:
    st.subheader("ML Experiment Results")

    if not st.session_state.get("ml_results"):
        st.info("Run **ML Lab** first to see ML evidence.")
        return

    ml_items = [i for i in package.get("all_items", []) if i.get("category") == CATEGORY_ML]
    if not ml_items:
        st.info("No ML results found in the evidence package.")
        return

    best = next((i for i in ml_items if i.get("is_best_model")), None)
    if best:
        metrics = best.get("metrics", {})
        primary_metric, primary_val = _get_primary_metric(metrics)
        st.success(
            f"**Best Model:** {best.get('model_name')} | "
            f"**{primary_metric}:** {primary_val:.4f}"
        )

    rows_data = []
    for item in ml_items:
        metrics = item.get("metrics", {})
        primary_metric, primary_val = _get_primary_metric(metrics)
        cv = item.get("cross_validation")
        cv_str = f"{cv['mean']:.4f} ± {cv['std']:.4f}" if cv else "—"
        rows_data.append({
            "Model": ("⭐ " if item.get("is_best_model") else "") + item.get("model_name", ""),
            "Problem Type": item.get("problem_type", ""),
            "Train Samples": item.get("training_samples", ""),
            "Test Samples": item.get("testing_samples", ""),
            primary_metric: f"{primary_val:.4f}",
            "CV Score": cv_str,
        })

    df_ml = pd.DataFrame(rows_data)
    st.dataframe(df_ml, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Detailed Metrics")
    for item in ml_items:
        label = ("⭐ " if item.get("is_best_model") else "") + item.get("model_name", "Model")
        with st.expander(label):
            metrics = item.get("metrics", {})
            if metrics:
                metric_cols = st.columns(len(metrics))
                for idx, (k, v) in enumerate(metrics.items()):
                    metric_cols[idx].metric(k.upper(), _format_metric_value(v))
            cv = item.get("cross_validation")
            if cv:
                st.caption(
                    f"Cross-validation ({cv.get('n_folds')} folds, {cv.get('scoring')}): "
                    f"{cv.get('mean', 0):.4f} ± {cv.get('std', 0):.4f}"
                )


def _get_primary_metric(metrics: dict) -> tuple[str, float]:
    """Pick the best metric to display for a model."""
    for m in ("f1", "accuracy", "roc_auc", "r2", "rmse", "mae"):
        val = metrics.get(m)
        if val is not None and not isinstance(val, bool) and isinstance(val, Real):
            return m.upper(), float(val)
    for k, v in metrics.items():
        if v is not None and not isinstance(v, bool) and isinstance(v, Real):
            return k.upper(), float(v)
    return "Score", 0.0


def _render_feature_tab(package: dict) -> None:
    st.subheader("Feature Importance")

    feat_items = [i for i in package.get("all_items", []) if i.get("category") == CATEGORY_FEATURE]
    if not feat_items:
        st.info("No feature importance data available. Run **ML Lab** first.")
        return

    model_names = list(dict.fromkeys(i.get("model_name", "") for i in feat_items))
    selected_model = st.selectbox("Select model", model_names)

    model_feats = [i for i in feat_items if i.get("model_name") == selected_model]
    model_feats = sorted(model_feats, key=lambda x: x.get("rank", 999))
    top_feats = model_feats[:20]

    if not top_feats:
        st.info("No feature importance data for this model.")
        return

    df_feat = pd.DataFrame(
        [{"Feature": f.get("feature", ""), "Importance": f.get("importance", 0)} for f in top_feats]
    )
    df_feat = df_feat.sort_values("Importance", ascending=True)

    fig = px.bar(
        df_feat,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Feature Importance — {selected_model} (top {len(top_feats)})",
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="Importance")
    st.plotly_chart(fig, use_container_width=True)

    df_display = pd.DataFrame(
        [
            {
                "Rank": f.get("rank"),
                "Feature": f.get("feature"),
                "Importance": f"{f.get('importance', 0):.6f}",
                "Priority": _priority_badge(f.get("priority", PRIORITY_MEDIUM)),
            }
            for f in top_feats
        ]
    )
    st.dataframe(df_display, use_container_width=True, hide_index=True)


def _render_warnings_tab(package: dict) -> None:
    warnings = package.get("warnings", [])
    limitations = package.get("limitations", [])

    st.subheader("Warnings")
    if warnings:
        for w in warnings:
            st.warning(w)
    else:
        st.success("No warnings.")

    st.divider()
    st.subheader("Limitations")
    if limitations:
        for lim in limitations:
            st.info(lim)
    else:
        st.success("No limitations noted.")


def _render_inspector_tab(package: dict) -> None:
    st.subheader("Evidence Package JSON")

    validation = package.get("validation", {})
    all_items = package.get("all_items", [])
    n_items = len(all_items)
    valid = validation.get("valid", False)
    categories = validation.get("categories", {})
    cat_str = " | ".join(f"{k}: {v}" for k, v in sorted(categories.items()))

    st.caption(
        f"Items: {n_items} | "
        f"Validation: {'✅ Valid' if valid else '❌ Invalid'} | "
        f"Categories: {cat_str}"
    )

    preview_package = {k: v for k, v in package.items() if k != "all_items"}
    preview_package["all_items"] = all_items[:50]
    preview_package["_preview_note"] = f"Showing first 50 of {n_items} items."
    st.json(preview_package)

    try:
        full_json = to_json(package)
        dataset_name = package.get("metadata", {}).get("dataset_name", "dataset")
        analysis_id = package.get("analysis_id", "")
        filename = f"evidence_{dataset_name}_{analysis_id}.json"
        st.download_button(
            label="⬇️ Download Full Evidence Package (JSON)",
            data=full_json,
            file_name=filename,
            mime="application/json",
        )
    except Exception as exc:
        st.error(f"Could not serialize evidence package: {exc}")

    st.divider()
    st.subheader("Validation Details")
    val_errors = validation.get("errors", [])
    val_warnings = validation.get("warnings", [])
    if val_errors:
        st.error(f"{len(val_errors)} validation error(s):")
        for e in val_errors:
            st.markdown(f"- {e}")
    if val_warnings:
        st.warning(f"{len(val_warnings)} validation warning(s):")
        for w in val_warnings:
            st.markdown(f"- {w}")
    if not val_errors and not val_warnings:
        st.success("Evidence package passed all validation checks.")


# ---------------------------------------------------------------------------
# Tab 7: AI Analyst — Phase 8 Conversational Chat
# ---------------------------------------------------------------------------

def _render_ai_analyst_tab(package: dict) -> None:
    """Phase 8 — Conversational AI Analyst with chat interface."""

    # ── Configuration status ──────────────────────────────────────────────
    if not is_configured():
        st.warning(
            "**GenAI is not configured.**  "
            "Set `OLLAMA_HOST` and `OLLAMA_MODEL` in `.env` (see `.env.example`) "
            "and run Ollama locally to enable AI analysis.  \n"
            "All Evidence View tabs above remain fully functional without GenAI."
        )
        return

    n_items = len(package.get("all_items", []))
    if n_items == 0:
        st.info(
            "Run a dataset analysis first. DataPilot will use your verified "
            "analytical results to answer questions."
        )
        return

    meta = package.get("metadata", {})
    st.caption(
        f"Model: `{get_model()}` · Dataset: **{meta.get('dataset_name', '?')}** · "
        f"{meta.get('rows', '?'):,} rows · {n_items} evidence items"
    )

    # ── Key Insights (collapsed by default) ───────────────────────────────
    with st.expander("✨ Generate Key Insights", expanded=False):
        _render_insights_section(package)

    st.divider()

    # ── Suggested questions ───────────────────────────────────────────────
    _render_suggested_questions(package)

    # ── Chat area ─────────────────────────────────────────────────────────
    _render_chat_area(package)


def _render_insights_section(package: dict) -> None:
    """Generate Key Insights collapsible panel."""
    st.caption(
        "DataPilot will generate a narrative summary of the most important "
        "findings from the Evidence Package."
    )

    if st.button("✨ Generate Key Insights", type="primary", key="btn_insights"):
        with st.spinner("Generating insights…"):
            result = generate_insights(package)
        st.session_state["ai_insights"] = result

    insights_result: dict | None = st.session_state.get("ai_insights")
    if insights_result:
        if insights_result.get("error"):
            st.error(f"Error: {insights_result['error']}")
        else:
            st.markdown(insights_result.get("insights", ""))

            valid_ids = insights_result.get("evidence_ids", [])
            invalid_ids = insights_result.get("invalid_ids", [])
            if valid_ids:
                with st.expander("Supporting Evidence"):
                    _render_evidence_citations(valid_ids, package)

            if invalid_ids:
                st.caption(
                    f"⚠️ {len(invalid_ids)} unverified reference(s) removed: "
                    f"{', '.join(invalid_ids)}"
                )

            limits = insights_result.get("limitations", [])
            if limits:
                with st.expander("Limitations"):
                    for lim in limits:
                        st.info(lim)


def _render_suggested_questions(package: dict) -> None:
    """Show clickable suggested questions based on available evidence."""
    suggestions = get_suggested_questions(package)
    if not suggestions:
        return

    st.markdown("**Suggested questions:**")
    cols = st.columns(min(len(suggestions), 4))
    for idx, suggestion in enumerate(suggestions[:4]):
        col = cols[idx % len(cols)]
        if col.button(suggestion, key=f"suggest_{idx}", use_container_width=True):
            # Inject into chat as if user typed it
            st.session_state["_pending_question"] = suggestion

    if len(suggestions) > 4:
        cols2 = st.columns(min(len(suggestions) - 4, 4))
        for idx, suggestion in enumerate(suggestions[4:8]):
            col = cols2[idx % len(cols2)]
            if col.button(suggestion, key=f"suggest_{idx + 4}", use_container_width=True):
                st.session_state["_pending_question"] = suggestion

    st.markdown("")


def _render_chat_area(package: dict) -> None:
    """Render the full chat interface."""
    # ── Toolbar ───────────────────────────────────────────────────────────
    col_title, col_clear, col_export_md, col_export_json = st.columns([3, 1, 1, 1])
    col_title.markdown("### Ask DataPilot")

    if col_clear.button("🗑️ Clear", help="Clear conversation history", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state.pop("ai_qa_history", None)
        st.session_state.pop("_pending_question", None)
        st.rerun()

    chat_history: list[dict] = st.session_state.get("chat_history", [])

    # Export buttons
    if chat_history:
        md_export = _export_chat_markdown(chat_history, package)
        col_export_md.download_button(
            "📄 MD",
            data=md_export,
            file_name="datapilot_chat.md",
            mime="text/markdown",
            help="Export conversation as Markdown",
            use_container_width=True,
        )
        json_export = _export_chat_json(chat_history)
        col_export_json.download_button(
            "📋 JSON",
            data=json_export,
            file_name="datapilot_chat.json",
            mime="application/json",
            help="Export conversation as JSON",
            use_container_width=True,
        )

    # ── Render existing messages ──────────────────────────────────────────
    for msg in chat_history:
        _render_chat_message(msg, package)

    # ── Empty state ───────────────────────────────────────────────────────
    if not chat_history:
        st.info(
            "Ask a question about your dataset, model, or analysis results. "
            "All answers are grounded in verified Python computations."
        )

    # ── Chat input ────────────────────────────────────────────────────────
    # Handle pending question from suggested-question buttons
    pending = st.session_state.pop("_pending_question", None)

    user_input = st.chat_input(
        "Ask DataPilot about your data…",
        key="chat_input_main",
    )

    question = pending or user_input

    if question and question.strip():
        _handle_question(question.strip(), package)


def _handle_question(question: str, package: dict) -> None:
    """Process a user question: append to history, call LLM, append answer."""
    chat_history: list[dict] = st.session_state.get("chat_history", [])

    # Append user message
    chat_history.append({"role": "user", "content": question})

    # Build assistant-turn-only history for context
    context_history = _to_context_format(chat_history[:-1])

    # Call LLM
    with st.spinner("Thinking…"):
        result = answer_question(question, package, chat_history=context_history)

    # Append assistant message
    assistant_entry: dict = {
        "role": "assistant",
        "content": result.get("answer", ""),
        "evidence_ids": result.get("evidence_ids", []),
        "invalid_ids":  result.get("invalid_ids", []),
        "limitations":  result.get("limitations", []),
        "intent":       result.get("intent", ""),
        "error":        result.get("error"),
    }
    chat_history.append(assistant_entry)

    # Cap history at 20 messages (10 turns) to prevent unbounded growth
    if len(chat_history) > 20:
        chat_history = chat_history[-20:]

    st.session_state["chat_history"] = chat_history
    st.rerun()


def _to_context_format(chat_history: list[dict]) -> list[dict]:
    """Convert internal chat history to the format expected by genai.answer_question."""
    result = []
    for msg in chat_history:
        role = msg.get("role", "")
        if role == "user":
            result.append({"role": "user", "content": msg.get("content", "")})
        elif role == "assistant":
            result.append({"role": "assistant", "content": msg.get("content", "")})
    return result


def _render_chat_message(msg: dict, package: dict) -> None:
    """Render a single chat message with evidence and limitations."""
    role = msg.get("role", "user")

    if role == "user":
        with st.chat_message("user"):
            st.markdown(msg.get("content", ""))
        return

    # Assistant message
    with st.chat_message("assistant"):
        error = msg.get("error")
        if error:
            st.error(f"Error: {error}")
            return

        content = msg.get("content", "")
        if content:
            st.markdown(content)

        evidence_ids = msg.get("evidence_ids", [])
        invalid_ids  = msg.get("invalid_ids", [])
        limitations  = msg.get("limitations", [])

        # Supporting evidence
        if evidence_ids:
            with st.expander(f"Supporting Evidence ({len(evidence_ids)} item{'s' if len(evidence_ids) != 1 else ''})"):
                _render_evidence_cards(evidence_ids, package)

        # Unverified references warning
        if invalid_ids:
            st.caption(f"⚠️ {len(invalid_ids)} unverified reference(s) removed from response")

        # Limitations
        if limitations:
            with st.expander("Limitations"):
                for lim in limitations:
                    st.caption(f"• {lim}")


# ---------------------------------------------------------------------------
# Evidence display helpers
# ---------------------------------------------------------------------------

def _render_evidence_cards(evidence_ids: list[str], package: dict) -> None:
    """Render inspectable evidence cards for each cited ID."""
    all_items = package.get("all_items", [])
    id_map = {item["id"]: item for item in all_items if "id" in item}

    found_any = False
    for eid in evidence_ids:
        item = id_map.get(eid)
        if not item:
            continue
        found_any = True
        _render_evidence_card(eid, item)

    if not found_any:
        st.caption("No matching evidence items found.")


def _render_evidence_card(eid: str, item: dict) -> None:
    """Render a single expandable evidence detail card."""
    summary = _citation_summary(item)
    category = item.get("category", "")
    priority = item.get("priority", PRIORITY_MEDIUM)
    badge = _priority_badge(priority)

    with st.expander(f"`{eid}` · {badge} · {summary[:60]}{'…' if len(summary) > 60 else ''}"):
        col_a, col_b = st.columns(2)
        col_a.markdown(f"**ID:** `{eid}`")
        col_a.markdown(f"**Category:** {category}")
        col_a.markdown(f"**Source:** {item.get('source_module', '—')}")
        col_b.markdown(f"**Priority:** {badge}")

        # Category-specific fields
        if category == "statistical":
            st.markdown("---")
            cols = st.columns(3)
            cols[0].markdown(f"**Test:** {item.get('test', '—')}")
            cols[1].markdown(f"**Variable 1:** {item.get('variable_1', '—')}")
            cols[2].markdown(f"**Variable 2:** {item.get('variable_2', '—') or '—'}")
            p = item.get("p_value")
            coef = item.get("coefficient")
            stat = item.get("statistic")
            cols2 = st.columns(3)
            cols2[0].markdown(f"**P-Value:** {p:.4f}" if p is not None else "**P-Value:** —")
            cols2[1].markdown(f"**Coefficient:** {coef:.4f}" if coef is not None else "**Coefficient:** —")
            cols2[2].markdown(f"**Statistic:** {stat:.4f}" if stat is not None else "**Statistic:** —")
            sig = item.get("significant")
            st.markdown(f"**Significant:** {'✅ Yes' if sig else '❌ No'}")

        elif category == "ml":
            st.markdown("---")
            st.markdown(f"**Model:** {item.get('model_name', '—')}")
            st.markdown(f"**Problem Type:** {item.get('problem_type', '—')}")
            metrics = item.get("metrics", {})
            if metrics:
                mcols = st.columns(min(len(metrics), 4))
                for i, (k, v) in enumerate(metrics.items()):
                    mcols[i % len(mcols)].metric(k.upper(), f"{v:.4f}" if v is not None else "—")

        elif category == "feature":
            st.markdown("---")
            cols = st.columns(3)
            cols[0].markdown(f"**Feature:** {item.get('feature', '—')}")
            cols[1].markdown(f"**Model:** {item.get('model_name', '—')}")
            imp = item.get("importance")
            cols[2].markdown(f"**Importance:** {imp:.6f}" if imp is not None else "**Importance:** —")
            rank = item.get("rank")
            if rank is not None:
                st.markdown(f"**Rank:** #{rank}")

        elif category == "eda":
            st.markdown("---")
            st.markdown(f"**Finding Type:** {item.get('finding_type', '—')}")
            msg = item.get("message", "")
            if msg:
                st.markdown(f"**Finding:** {msg}")

        elif category == "dataset":
            st.markdown("---")
            st.markdown(f"**Metric:** {item.get('metric', '—')}")
            st.markdown(f"**Value:** {item.get('value', '—')}")

        elif category == "quality":
            st.markdown("---")
            st.markdown(f"**Severity:** {item.get('severity', '—')}")
            st.markdown(f"**Column:** {item.get('column', '—') or 'dataset-level'}")
            st.markdown(f"**Issue:** {item.get('message', '—')}")

        # Interpretation / limitation
        interp = item.get("interpretation", "")
        if interp:
            st.markdown("---")
            st.markdown(f"**Interpretation:** {interp}")

        lim = item.get("limitation", "")
        if lim:
            st.caption(f"⚠️ {lim}")


def _render_evidence_citations(evidence_ids: list[str], package: dict) -> None:
    """Show a compact table of cited evidence items (used in insights section)."""
    all_items = package.get("all_items", [])
    id_map = {item["id"]: item for item in all_items if "id" in item}

    rows = []
    for eid in evidence_ids:
        item = id_map.get(eid)
        if not item:
            continue
        rows.append({
            "ID": eid,
            "Category": item.get("category", ""),
            "Source": item.get("source_module", ""),
            "Summary": _citation_summary(item),
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No matching evidence items found.")


def _citation_summary(item: dict) -> str:
    """Build a one-line summary for an evidence item citation."""
    category = item.get("category", "")

    if category == "statistical":
        v1 = item.get("variable_1", "")
        v2 = item.get("variable_2", "")
        p = item.get("p_value")
        test = item.get("test", "")
        p_str = f"p={p:.4f}" if p is not None else ""
        return f"{test}: {v1} × {v2} {p_str}".strip()

    if category == "ml":
        name = item.get("model_name", "")
        metrics = item.get("metrics", {})
        m_str = ", ".join(f"{k}={v:.4f}" for k, v in list(metrics.items())[:2] if v is not None)
        return f"{name} — {m_str}"

    if category == "feature":
        feat = item.get("feature", "")
        imp = item.get("importance")
        model = item.get("model_name", "")
        imp_str = f"importance={imp:.4f}" if imp is not None else ""
        return f"{feat} ({model}) {imp_str}".strip()

    if category == "eda":
        return item.get("message", item.get("finding_type", ""))[:80]

    return item.get("interpretation", item.get("message", ""))[:80]


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _export_chat_markdown(chat_history: list[dict], package: dict) -> str:
    """Export conversation as Markdown."""
    meta = package.get("metadata", {}) if package else {}
    lines = [
        f"# DataPilot Conversation Export",
        f"",
        f"**Dataset:** {meta.get('dataset_name', 'unknown')}",
        f"",
        "---",
        "",
    ]
    for msg in chat_history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            lines.append(f"**You:** {content}")
            lines.append("")
        elif role == "assistant":
            if msg.get("error"):
                lines.append(f"**DataPilot:** ⚠️ Error: {msg['error']}")
            else:
                lines.append(f"**DataPilot:**")
                lines.append("")
                lines.append(content)
                ev_ids = msg.get("evidence_ids", [])
                if ev_ids:
                    lines.append("")
                    lines.append(f"*Supporting Evidence: {', '.join(ev_ids)}*")
                limits = msg.get("limitations", [])
                for lim in limits:
                    lines.append(f"*⚠️ {lim}*")
            lines.append("")
            lines.append("---")
            lines.append("")
    return "\n".join(lines)


def _export_chat_json(chat_history: list[dict]) -> str:
    """Export conversation as JSON."""
    try:
        return json.dumps(chat_history, ensure_ascii=False, indent=2, default=str)
    except Exception:
        return "[]"
