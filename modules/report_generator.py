"""
report_generator.py — AI Report Generation
Phase 9 — DataPilot v0.9.0

Builds structured data science reports from the EvidencePackage.

Architecture:
    EvidencePackage
        ↓
    build_report_context()      — pure extraction, no LLM
        ↓
    _build_all_sections()       — deterministic section content
        ↓
    [optional] GenAI narrative  — executive summary + conclusion (one LLM call)
        ↓
    render_markdown_report()    — Markdown string
    render_html_report()        — standalone HTML string
    render_pdf_report()         — PDF bytes via reportlab (optional)

Evidence-First Rules (non-negotiable):
- Never send raw dataset to Claude.
- Never allow Claude to invent numerical results.
- All numerical facts originate from the EvidencePackage.
"""

from __future__ import annotations

import base64
import html as _html_lib
import re
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

# ── Optional dependencies ─────────────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors as rl_colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, Image as _RLImage,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    _REPORTLAB_AVAILABLE = True
except ImportError:
    _REPORTLAB_AVAILABLE = False

from modules.evidence import (
    CATEGORY_DATASET,
    CATEGORY_EDA,
    CATEGORY_FEATURE,
    CATEGORY_ML,
    CATEGORY_QUALITY,
    CATEGORY_STATISTICAL,
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    PRIORITY_LOW,
)
from utils.helpers import format_metric_value

# ── Constants ─────────────────────────────────────────────────────────────────

REPORT_VERSION = "1.0"
_DATAPILOT_VERSION = "0.9.0"

# Primary metric preference order for ML section
_PRIMARY_METRICS = ("f1", "accuracy", "roc_auc", "r2", "rmse", "mae")


# ══════════════════════════════════════════════════════════════════════════════
# Report context — pure data extraction from EvidencePackage
# ══════════════════════════════════════════════════════════════════════════════

def build_report_context(package: dict) -> dict:
    """
    Extract structured report data from an EvidencePackage.

    Returns a flat, JSON-safe dict that section builders consume.
    No LLM calls. Never raises — returns a minimal context on failure.
    """
    try:
        all_items = package.get("all_items", [])

        def _cat(cat: str) -> list[dict]:
            return [i for i in all_items if i.get("category") == cat]

        meta = package.get("metadata", {})
        ds   = package.get("dataset_summary", {})
        dq   = package.get("data_quality", {})

        ml_items   = _cat(CATEGORY_ML)
        feat_items = _cat(CATEGORY_FEATURE)
        stat_items = _cat(CATEGORY_STATISTICAL)
        eda_items  = _cat(CATEGORY_EDA)
        qual_items = _cat(CATEGORY_QUALITY)

        best_model      = next((i for i in ml_items if i.get("is_best_model")), None)
        best_model_name = best_model.get("model_name") if best_model else None
        best_feat_items = (
            [f for f in feat_items if f.get("model_name") == best_model_name]
            if best_model_name else feat_items
        )

        return {
            # Metadata
            "analysis_id":         package.get("analysis_id", ""),
            "dataset_name":        meta.get("dataset_name", "dataset"),
            "created_at":          meta.get("created_at", ""),
            "datapilot_version":   meta.get("datapilot_version", _DATAPILOT_VERSION),
            "target_col":          meta.get("target_col"),
            "problem_type":        meta.get("problem_type"),
            "classification_type": meta.get("classification_type"),
            # Dataset shape
            "rows":            ds.get("rows", 0),
            "cols":            ds.get("cols", 0),
            "memory_mb":       float(ds.get("memory_mb") or 0.0),
            "missing_cells":   ds.get("missing_cells", 0),
            "missing_pct":     float(ds.get("missing_pct") or 0.0),
            "duplicate_rows":  ds.get("duplicate_rows", 0),
            "numerical_cols":  ds.get("numerical_cols", []) or [],
            "categorical_cols":ds.get("categorical_cols", []) or [],
            "datetime_cols":   ds.get("datetime_cols", []) or [],
            # Data quality
            "quality_issues":        dq.get("issues", []) or [],
            "constant_cols":         dq.get("constant_cols", []) or [],
            "high_cardinality_cols": dq.get("high_cardinality_cols", []) or [],
            "total_missing":         dq.get("total_missing", 0),
            "total_missing_pct":     float(dq.get("total_missing_pct") or 0.0),
            # Evidence items
            "stat_items":      stat_items,
            "eda_items":       eda_items,
            "ml_items":        ml_items,
            "feat_items":      best_feat_items,
            "all_feat_items":  feat_items,
            "qual_items":      qual_items,
            "all_items":       all_items,
            # ML summary
            "best_model":      best_model,
            "best_model_name": best_model_name,
            # Package-level
            "warnings":    package.get("warnings", []) or [],
            "limitations": package.get("limitations", []) or [],
            "validation":  package.get("validation", {}),
        }
    except Exception:
        return {
            "dataset_name": "unknown", "rows": 0, "cols": 0,
            "missing_pct": 0.0, "missing_cells": 0, "duplicate_rows": 0,
            "numerical_cols": [], "categorical_cols": [], "datetime_cols": [],
            "quality_issues": [], "constant_cols": [], "high_cardinality_cols": [],
            "total_missing": 0, "total_missing_pct": 0.0,
            "stat_items": [], "eda_items": [], "ml_items": [],
            "feat_items": [], "all_feat_items": [], "qual_items": [],
            "all_items": [], "best_model": None, "best_model_name": None,
            "warnings": [], "limitations": [], "validation": {},
            "analysis_id": "", "created_at": "",
            "datapilot_version": _DATAPILOT_VERSION,
            "target_col": None, "problem_type": None, "classification_type": None,
            "memory_mb": 0.0,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Deterministic section builders
# ══════════════════════════════════════════════════════════════════════════════

def _section_dataset_overview(ctx: dict) -> dict:
    rows       = ctx.get("rows", 0)
    cols       = ctx.get("cols", 0)
    mem        = ctx.get("memory_mb", 0.0)
    dup        = ctx.get("duplicate_rows", 0)
    miss_pct   = ctx.get("missing_pct", 0.0)
    miss_cells = ctx.get("missing_cells", 0)
    num_cols   = ctx.get("numerical_cols", [])
    cat_cols   = ctx.get("categorical_cols", [])
    dt_cols    = ctx.get("datetime_cols", [])
    target     = ctx.get("target_col")
    prob_type  = ctx.get("problem_type")

    lines = ["| Property | Value |", "|----------|-------|"]
    lines.append(f"| Rows | {rows:,} |")
    lines.append(f"| Columns | {cols} |")
    lines.append(f"| Memory | {mem:.2f} MB |")
    lines.append(f"| Missing Cells | {miss_cells:,} ({miss_pct:.1f}%) |")
    lines.append(f"| Duplicate Rows | {dup:,} |")
    lines.append(f"| Numerical Columns | {len(num_cols)} |")
    lines.append(f"| Categorical Columns | {len(cat_cols)} |")
    if dt_cols:
        lines.append(f"| Datetime Columns | {len(dt_cols)} |")
    if target:
        lines.append(f"| Target Column | `{target}` |")
    if prob_type:
        lines.append(f"| Problem Type | {prob_type.capitalize()} |")
    table = "\n".join(lines)

    detail_parts = []
    if num_cols:
        detail_parts.append(
            f"**Numerical ({len(num_cols)}):** "
            + ", ".join(f"`{c}`" for c in num_cols[:20])
            + (" …" if len(num_cols) > 20 else "")
        )
    if cat_cols:
        detail_parts.append(
            f"**Categorical ({len(cat_cols)}):** "
            + ", ".join(f"`{c}`" for c in cat_cols[:20])
            + (" …" if len(cat_cols) > 20 else "")
        )
    if dt_cols:
        detail_parts.append(
            f"**Datetime ({len(dt_cols)}):** " + ", ".join(f"`{c}`" for c in dt_cols)
        )

    content = table + ("\n\n" + "\n\n".join(detail_parts) if detail_parts else "")

    return {
        "title": "Dataset Overview",
        "content_md": content,
        "evidence_ids": ["dataset_001", "dataset_002", "dataset_003", "dataset_004"],
        "available": True,
    }


def _section_data_quality(ctx: dict) -> dict:
    issues     = ctx.get("quality_issues", [])
    const_cols = ctx.get("constant_cols", [])
    hc_cols    = ctx.get("high_cardinality_cols", [])
    dup        = ctx.get("duplicate_rows", 0)
    miss_pct   = ctx.get("missing_pct", 0.0)

    lines = []

    if not issues and dup == 0 and not const_cols:
        lines.append(
            "No major data quality issues were detected by the implemented checks. "
            "This does not guarantee the dataset is universally error-free."
        )
    else:
        if dup > 0:
            lines.append(f"- **Duplicate rows:** {dup:,} detected.")
        if miss_pct > 0:
            lines.append(f"- **Missing values:** {miss_pct:.1f}% of cells are missing.")
        if const_cols:
            lines.append(
                f"- **Constant columns:** "
                + ", ".join(f"`{c}`" for c in const_cols[:10])
                + (" …" if len(const_cols) > 10 else "")
            )
        if hc_cols:
            lines.append(
                f"- **High-cardinality columns:** "
                + ", ".join(f"`{c}`" for c in hc_cols[:10])
                + (" …" if len(hc_cols) > 10 else "")
            )

    if issues:
        lines.append("")
        lines.append("| Severity | Type | Column | Message |")
        lines.append("|----------|------|--------|---------|")
        for issue in issues[:30]:
            sev   = issue.get("severity", "info")
            itype = issue.get("type", "")
            col   = issue.get("column") or "—"
            msg   = (issue.get("message") or "")[:80]
            lines.append(f"| {sev.capitalize()} | {itype} | `{col}` | {msg} |")
        if len(issues) > 30:
            lines.append(f"| … | | | *{len(issues) - 30} more issues omitted* |")

    qual_ids = [i.get("id") for i in ctx.get("qual_items", []) if i.get("id")]
    return {
        "title": "Data Quality Assessment",
        "content_md": "\n".join(lines),
        "evidence_ids": qual_ids,
        "available": True,
    }


def _section_eda_findings(ctx: dict) -> dict:
    eda_items = ctx.get("eda_items", [])
    if not eda_items:
        return {
            "title": "Exploratory Data Analysis",
            "content_md": "No EDA analysis is available. Run **Exploration** to generate EDA findings.",
            "evidence_ids": [],
            "available": False,
        }

    corr_items  = [i for i in eda_items if i.get("finding_type") == "correlation"]
    other_items = [i for i in eda_items if i.get("finding_type") != "correlation"]

    lines = []

    if corr_items:
        lines.append("### Strongest Correlations")
        lines.append("")
        lines.append("| Variable 1 | Variable 2 | Method | Correlation |")
        lines.append("|-----------|-----------|--------|-------------|")
        for item in corr_items[:15]:
            v1     = item.get("variable_1") or "—"
            v2     = item.get("variable_2") or "—"
            method = item.get("method", "")
            val    = item.get("value")
            val_s  = f"{val:.4f}" if val is not None else "—"
            lines.append(f"| `{v1}` | `{v2}` | {method} | {val_s} |")
        lines.append("")
        lines.append(
            "*Correlation measures linear association only. It does not establish causation.*"
        )

    if other_items:
        lines.append("")
        lines.append("### Notable Findings")
        lines.append("")
        for item in other_items[:20]:
            msg = item.get("message") or item.get("finding_type") or ""
            eid = item.get("id", "")
            if msg:
                lines.append(f"- {msg} `({eid})`")

    eda_ids = [i.get("id") for i in eda_items if i.get("id")]
    return {
        "title": "Exploratory Data Analysis",
        "content_md": "\n".join(lines),
        "evidence_ids": eda_ids,
        "available": True,
    }


def _section_statistical_analysis(ctx: dict) -> dict:
    stat_items = ctx.get("stat_items", [])
    if not stat_items:
        return {
            "title": "Statistical Analysis",
            "content_md": (
                "No statistical analysis is available. "
                "Run **Statistics** to generate statistical findings."
            ),
            "evidence_ids": [],
            "available": False,
        }

    n_sig = sum(1 for i in stat_items if i.get("significant"))
    lines = [
        f"{len(stat_items)} statistical test(s) performed. "
        f"**{n_sig} significant** at the reported alpha level.",
        "",
        "| ID | Test | Variable 1 | Variable 2 | Statistic | P-Value | Sig. |",
        "|----|------|-----------|-----------|-----------|---------|------|",
    ]
    for item in stat_items:
        eid    = item.get("id", "")
        test   = item.get("test", "")
        v1     = item.get("variable_1") or "—"
        v2     = item.get("variable_2") or "—"
        stat   = item.get("statistic")
        pval   = item.get("p_value")
        sig    = item.get("significant")
        stat_s = f"{stat:.4f}" if stat is not None else "—"
        pval_s = f"{pval:.4f}" if pval is not None else "—"
        sig_s  = "✓" if sig else "✗"
        lines.append(f"| `{eid}` | {test} | `{v1}` | `{v2}` | {stat_s} | {pval_s} | {sig_s} |")

    lines.append("")
    lines.append(
        "*Statistical significance does not imply causation. "
        "Review assumptions for each test type.*"
    )

    stat_ids = [i.get("id") for i in stat_items if i.get("id")]
    return {
        "title": "Statistical Analysis",
        "content_md": "\n".join(lines),
        "evidence_ids": stat_ids,
        "available": True,
    }


def _section_machine_learning(ctx: dict) -> dict:
    ml_items  = ctx.get("ml_items", [])
    if not ml_items:
        return {
            "title": "Machine Learning Analysis",
            "content_md": (
                "No machine-learning analysis is available. "
                "Run **ML Lab** to train and evaluate models."
            ),
            "evidence_ids": [],
            "available": False,
        }

    target    = ctx.get("target_col") or "unknown"
    prob_type = ctx.get("problem_type") or "unknown"
    best      = ctx.get("best_model")

    # Determine primary metric
    primary_metric = "Score"
    for m in _PRIMARY_METRICS:
        if any(m in (item.get("metrics") or {}) for item in ml_items):
            primary_metric = m.upper()
            break

    lines = []
    lines.append("### Problem Setup")
    lines.append("")
    lines.append(f"- **Target column:** `{target}`")
    lines.append(f"- **Problem type:** {prob_type.capitalize()}")
    if best:
        ts = best.get("training_samples")
        tt = best.get("testing_samples")
        if ts:
            lines.append(f"- **Training samples:** {ts:,}")
        if tt:
            lines.append(f"- **Test samples:** {tt:,}")
        cv = best.get("cross_validation")
        if cv:
            lines.append(
                f"- **Cross-validation:** {cv.get('n_folds')} folds "
                f"({cv.get('scoring')}): "
                f"{cv.get('mean', 0):.4f} ± {cv.get('std', 0):.4f}"
            )

    # Collect available metric keys
    all_metric_keys: list[str] = []
    for m in _PRIMARY_METRICS:
        if any(m in (item.get("metrics") or {}) for item in ml_items):
            if m not in all_metric_keys:
                all_metric_keys.append(m)

    lines.append("")
    lines.append("### Model Comparison")
    lines.append("")
    header_cols = ["Model"] + [m.upper() for m in all_metric_keys[:4]] + ["CV Score"]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "|".join(["---"] * len(header_cols)) + "|")

    for item in ml_items:
        name    = ("⭐ " if item.get("is_best_model") else "") + item.get("model_name", "Model")
        metrics = item.get("metrics") or {}
        cv      = item.get("cross_validation")
        cv_s    = (f"{cv['mean']:.4f} ± {cv['std']:.4f}" if cv else "—")
        mvals   = [
            format_metric_value(metrics.get(m), none_text="—")
            for m in all_metric_keys[:4]
        ]
        lines.append("| " + " | ".join([name] + mvals + [cv_s]) + " |")

    if best:
        bm_name    = best.get("model_name", "")
        bm_metrics = best.get("metrics") or {}
        metric_details = ", ".join(
            f"**{k.upper()}** = {format_metric_value(v)}"
            for k, v in bm_metrics.items()
            if v is not None
        )
        lines.append("")
        lines.append("### Best Model")
        lines.append("")
        lines.append(
            f"The **{bm_name}** model achieved the highest {primary_metric} "
            f"on the available test data. Metrics: {metric_details}."
        )
        lines.append("")
        lines.append(
            "*These metrics reflect performance on a held-out test split of this specific dataset. "
            "They do not guarantee equivalent performance on new or differently distributed data.*"
        )

    ml_ids = [i.get("id") for i in ml_items if i.get("id")]
    return {
        "title": "Machine Learning Analysis",
        "content_md": "\n".join(lines),
        "evidence_ids": ml_ids,
        "available": True,
    }


def _section_feature_importance(ctx: dict) -> dict:
    feat_items = ctx.get("feat_items", [])
    if not feat_items:
        return {
            "title": "Feature Importance",
            "content_md": (
                "No feature importance data is available. "
                "Run **ML Lab** to compute feature importance."
            ),
            "evidence_ids": [],
            "available": False,
        }

    model_name   = ctx.get("best_model_name") or (feat_items[0].get("model_name") if feat_items else "Model")
    sorted_feats = sorted(feat_items, key=lambda x: x.get("rank") or 999)[:20]

    lines = [
        f"Feature importance for model: **{model_name}**",
        "",
        "| Rank | Feature | Importance |",
        "|------|---------|------------|",
    ]
    for item in sorted_feats:
        rank  = item.get("rank") or "—"
        feat  = item.get("feature") or "—"
        imp   = item.get("importance")
        imp_s = f"{imp:.6f}" if imp is not None else "—"
        lines.append(f"| {rank} | `{feat}` | {imp_s} |")

    lines.append("")
    lines.append(
        "*Feature importance indicates each feature's contribution to model predictions. "
        "It does not imply that features cause the target variable.*"
    )

    feat_ids = [i.get("id") for i in sorted_feats if i.get("id")]
    return {
        "title": "Feature Importance",
        "content_md": "\n".join(lines),
        "evidence_ids": feat_ids,
        "available": True,
    }


def _section_limitations(ctx: dict, extra_limitations: list[str] | None = None) -> dict:
    limitations = list(ctx.get("limitations", []))
    warnings    = list(ctx.get("warnings", []))

    if extra_limitations:
        for lim in extra_limitations:
            if lim and lim not in limitations:
                limitations.append(lim)

    structural = []
    if not ctx.get("stat_items"):
        structural.append("No statistical analysis was performed for this report.")
    if not ctx.get("ml_items"):
        structural.append("No machine-learning analysis was performed for this report.")

    all_lims = limitations + structural

    if not all_lims and not warnings:
        content = (
            "No specific limitations were recorded by the analytical pipeline. "
            "Standard data science limitations apply: observational data "
            "cannot establish causation, and model performance is evaluated "
            "on a single held-out test split."
        )
    else:
        parts = []
        if all_lims:
            parts.append("### Analytical Limitations")
            for lim in all_lims:
                parts.append(f"- {lim}")
        if warnings:
            parts.append("")
            parts.append("### Warnings")
            for w in warnings:
                parts.append(f"- {w}")
        content = "\n".join(parts)

    return {
        "title": "Limitations",
        "content_md": content,
        "evidence_ids": [],
        "available": True,
    }


def _section_evidence_references(cited_ids: set, ctx: dict) -> dict:
    all_items = ctx.get("all_items", [])
    id_map    = {item.get("id"): item for item in all_items if item.get("id")}

    if not cited_ids:
        return {
            "title": "Evidence References",
            "content_md": "No evidence IDs were cited in this report.",
            "evidence_ids": [],
            "available": False,
        }

    lines = [
        "| Evidence ID | Category | Source | Summary |",
        "|-------------|----------|--------|---------|",
    ]
    for eid in sorted(cited_ids):
        item = id_map.get(eid)
        if not item:
            continue
        cat     = item.get("category", "")
        src     = item.get("source_module", "")
        summary = _evidence_summary(item)[:70]
        lines.append(f"| `{eid}` | {cat} | {src} | {summary} |")

    return {
        "title": "Evidence References",
        "content_md": "\n".join(lines),
        "evidence_ids": list(cited_ids),
        "available": True,
    }


def _evidence_summary(item: dict) -> str:
    """One-line summary of an evidence item."""
    cat = item.get("category", "")
    if cat == "statistical":
        v1 = item.get("variable_1", "")
        v2 = item.get("variable_2", "")
        p  = item.get("p_value")
        return f"{item.get('test', '')} {v1}x{v2} p={p:.4f}" if p is not None else f"{v1}x{v2}"
    if cat == "ml":
        name = item.get("model_name", "")
        m    = item.get("metrics") or {}
        ms   = ", ".join(
            f"{k}={format_metric_value(v)}"
            for k, v in list(m.items())[:2]
            if v is not None
        )
        return f"{name} {ms}"
    if cat == "feature":
        imp = item.get("importance")
        return f"{item.get('feature', '')} imp={imp:.4f}" if imp is not None else item.get("feature", "")
    if cat == "eda":
        return (item.get("message") or item.get("finding_type") or "")[:70]
    return (item.get("interpretation") or item.get("message") or "")[:70]


# ══════════════════════════════════════════════════════════════════════════════
# Deterministic narrative fallbacks (no AI required)
# ══════════════════════════════════════════════════════════════════════════════

def _deterministic_executive_summary(ctx: dict) -> str:
    dataset_name = ctx.get("dataset_name", "the dataset")
    rows         = ctx.get("rows", 0)
    cols         = ctx.get("cols", 0)
    miss_pct     = ctx.get("missing_pct", 0.0)
    dup_rows     = ctx.get("duplicate_rows", 0)
    stat_items   = ctx.get("stat_items", [])
    best         = ctx.get("best_model")

    parts: list[str] = []

    overview = (
        f"This report presents the automated data analysis results for "
        f"**{dataset_name}** ({rows:,} rows x {cols} columns)."
    )
    quality_notes = []
    if miss_pct > 0:
        quality_notes.append(f"{miss_pct:.1f}% missing values")
    if dup_rows > 0:
        quality_notes.append(f"{dup_rows:,} duplicate rows")
    if quality_notes:
        overview += f" The dataset contains {' and '.join(quality_notes)}."
    parts.append(overview)

    if stat_items:
        n_sig = sum(1 for i in stat_items if i.get("significant"))
        parts.append(
            f"Statistical analysis evaluated {len(stat_items)} relationship(s). "
            f"**{n_sig}** of these were statistically significant at the reported alpha level. "
            f"Statistical significance does not imply causation."
        )

    if best:
        bm_name = best.get("model_name", "best model")
        bm_metr = best.get("metrics") or {}
        primary = next(
            (m for m in _PRIMARY_METRICS if m in bm_metr and bm_metr[m] is not None), None
        )
        if primary:
            val = bm_metr[primary]
            parts.append(
                f"Machine-learning models were evaluated on the target variable. "
                f"The **{bm_name}** model achieved the highest "
                f"{primary.upper()} = **{format_metric_value(val)}** on the test split."
            )

    return "\n\n".join(parts)


def _deterministic_conclusion(ctx: dict) -> str:
    dataset_name = ctx.get("dataset_name", "the dataset")
    stat_items   = ctx.get("stat_items", [])
    best         = ctx.get("best_model")
    limitations  = ctx.get("limitations", [])

    findings: list[str] = []
    n_sig = sum(1 for i in stat_items if i.get("significant"))
    if stat_items:
        findings.append(
            f"{n_sig} statistically significant relationship(s) identified "
            f"from {len(stat_items)} test(s)"
        )

    if best:
        bm_name = best.get("model_name", "the best model")
        bm_metr = best.get("metrics") or {}
        primary = next(
            (m for m in _PRIMARY_METRICS if m in bm_metr and bm_metr[m] is not None), None
        )
        if primary:
            val = bm_metr[primary]
            findings.append(f"the {bm_name} achieved {primary.upper()} = {format_metric_value(val)}")

    parts: list[str] = []
    if findings:
        parts.append(
            f"The analysis of **{dataset_name}** revealed: "
            + "; ".join(findings) + "."
        )
    else:
        parts.append(
            f"The automated analysis of **{dataset_name}** has been completed. "
            f"Review the sections above for detailed findings."
        )

    parts.append(
        "All numerical results in this report originate from Python-computed evidence. "
        "The AI interpretation layer explains these findings but does not produce "
        "analytical values independently."
    )

    if limitations:
        lim_str = "; ".join(limitations[:3])
        if not lim_str.endswith("."):
            lim_str += "."
        parts.append(f"Key limitations: {lim_str}")

    return "\n\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# Section assembly
# ══════════════════════════════════════════════════════════════════════════════

def _build_all_sections(ctx: dict, narrative: dict | None) -> dict:
    """
    Build all report sections from context + optional AI narrative.

    Returns an ordered dict of section_id -> section_dict.
    Each section has: title, content_md, evidence_ids, available, [ai_generated].
    """
    # ── Header ────────────────────────────────────────────────────────────
    meta_parts = [f"**DataPilot v{ctx.get('datapilot_version', _DATAPILOT_VERSION)}**"]
    meta_parts.append(f"Dataset: **{ctx.get('dataset_name', 'Dataset')}**")
    if ctx.get("target_col"):
        meta_parts.append(f"Target: `{ctx['target_col']}`")
    if ctx.get("problem_type"):
        meta_parts.append(f"Problem: {ctx['problem_type'].capitalize()}")
    if ctx.get("created_at"):
        try:
            dt = datetime.fromisoformat(ctx["created_at"].replace("Z", "+00:00"))
            meta_parts.append(f"Generated: {dt.strftime('%Y-%m-%d %H:%M UTC')}")
        except Exception:
            pass

    sections: dict[str, dict] = {}

    sections["header"] = {
        "title": "AI Data Science Analysis Report",
        "content_md": " | ".join(meta_parts),
        "evidence_ids": [],
        "available": True,
    }

    # ── Executive summary ─────────────────────────────────────────────────
    if narrative and narrative.get("executive_summary"):
        exec_content = narrative["executive_summary"]
        exec_ids     = narrative.get("evidence_ids", [])
        exec_lims    = narrative.get("limitations", [])
        exec_ai      = True
    else:
        exec_content = _deterministic_executive_summary(ctx)
        exec_ids     = []
        exec_lims    = []
        exec_ai      = False

    sections["executive_summary"] = {
        "title":        "Executive Summary",
        "content_md":   exec_content,
        "evidence_ids": exec_ids,
        "limitations":  exec_lims,
        "ai_generated": exec_ai,
        "available":    True,
    }

    # ── Deterministic analytical sections ────────────────────────────────
    sections["dataset_overview"]     = _section_dataset_overview(ctx)
    sections["data_quality"]         = _section_data_quality(ctx)
    sections["eda_findings"]         = _section_eda_findings(ctx)
    sections["statistical_analysis"] = _section_statistical_analysis(ctx)
    sections["machine_learning"]     = _section_machine_learning(ctx)
    sections["feature_importance"]   = _section_feature_importance(ctx)

    # ── Conclusion ────────────────────────────────────────────────────────
    if narrative and narrative.get("conclusion"):
        concl_content = narrative["conclusion"]
        concl_ids     = narrative.get("evidence_ids", [])
        concl_ai      = True
        extra_lims    = narrative.get("limitations", [])
    else:
        concl_content = _deterministic_conclusion(ctx)
        concl_ids     = []
        concl_ai      = False
        extra_lims    = []

    sections["conclusion"] = {
        "title":        "Conclusion",
        "content_md":   concl_content,
        "evidence_ids": concl_ids,
        "ai_generated": concl_ai,
        "available":    True,
    }

    # ── Limitations ───────────────────────────────────────────────────────
    sections["limitations"] = _section_limitations(ctx, extra_lims)

    # ── Evidence references ───────────────────────────────────────────────
    all_cited: set[str] = set()
    for sec in sections.values():
        for eid in sec.get("evidence_ids", []):
            if eid:
                all_cited.add(eid)
    sections["evidence_references"] = _section_evidence_references(all_cited, ctx)

    return sections


# ══════════════════════════════════════════════════════════════════════════════
# Chart generation (matplotlib → base64 PNG)
# ══════════════════════════════════════════════════════════════════════════════

def _chart_feature_importance_b64(feat_items: list) -> str | None:
    """Generate a feature importance bar chart as base64 PNG."""
    if not _MATPLOTLIB_AVAILABLE or not feat_items:
        return None
    try:
        sorted_items = sorted(feat_items, key=lambda x: x.get("rank") or 999)[:15]
        features     = [str(i.get("feature") or "") for i in sorted_items]
        importances  = [float(i.get("importance") or 0) for i in sorted_items]
        features     = list(reversed(features))
        importances  = list(reversed(importances))

        fig, ax = plt.subplots(figsize=(8, max(3.5, len(features) * 0.38)))
        ax.barh(features, importances, color="#1a237e", alpha=0.8)
        ax.set_xlabel("Importance", fontsize=9)
        ax.set_title("Feature Importance", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(importances) * 1.15 if importances else 1)
        ax.tick_params(labelsize=8)
        plt.tight_layout()

        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception:
        return None


def _chart_model_comparison_b64(ml_items: list) -> str | None:
    """Generate a model comparison bar chart as base64 PNG."""
    if not _MATPLOTLIB_AVAILABLE or len(ml_items) < 2:
        return None
    try:
        primary = next(
            (m for m in _PRIMARY_METRICS
             if any(m in (item.get("metrics") or {}) for item in ml_items)),
            None,
        )
        if not primary:
            return None

        models  = [str(i.get("model_name") or f"Model {j}") for j, i in enumerate(ml_items)]
        scores  = [float((i.get("metrics") or {}).get(primary) or 0) for i in ml_items]
        colours = ["#4caf50" if i.get("is_best_model") else "#1a237e" for i in ml_items]

        fig, ax = plt.subplots(figsize=(max(5, len(models) * 1.4), 4))
        bars = ax.bar(models, scores, color=colours, alpha=0.85)
        ax.set_ylabel(primary.upper(), fontsize=9)
        ax.set_title(f"Model Comparison — {primary.upper()}", fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(scores) * 1.2 if scores else 1)
        plt.xticks(rotation=20, ha="right", fontsize=8)
        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(scores) * 0.01,
                f"{score:.4f}",
                ha="center", va="bottom", fontsize=8,
            )
        plt.tight_layout()

        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Markdown renderer
# ══════════════════════════════════════════════════════════════════════════════

def render_markdown_report(sections: dict, ctx: dict) -> str:
    """Assemble the complete Markdown report from sections."""
    header_sec = sections.get("header", {})
    meta_line  = header_sec.get("content_md", "")

    lines: list[str] = [
        "# AI Data Science Analysis Report",
        "",
        meta_line,
        "",
        "---",
        "",
    ]

    order = [
        ("executive_summary",    "## Executive Summary"),
        ("dataset_overview",     "## 1. Dataset Overview"),
        ("data_quality",         "## 2. Data Quality Assessment"),
        ("eda_findings",         "## 3. Exploratory Data Analysis"),
        ("statistical_analysis", "## 4. Statistical Analysis"),
        ("machine_learning",     "## 5. Machine Learning Analysis"),
        ("feature_importance",   "## 6. Feature Importance"),
        ("limitations",          "## 7. Limitations"),
        ("conclusion",           "## 8. Conclusion"),
        ("evidence_references",  "## Evidence References"),
    ]

    for sec_id, heading in order:
        sec     = sections.get(sec_id, {})
        content = (sec.get("content_md") or "").strip()
        ai_tag  = " *(AI-generated)*" if sec.get("ai_generated") else ""
        lines.append(f"{heading}{ai_tag}")
        lines.append("")
        lines.append(content if content else "*No data available for this section.*")
        lines.append("")
        lines.append("---")
        lines.append("")

    lines.append(
        f"*Generated by DataPilot v{ctx.get('datapilot_version', _DATAPILOT_VERSION)} — "
        f"Evidence-First Generative AI Data Scientist*"
    )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# HTML renderer
# ══════════════════════════════════════════════════════════════════════════════

_HTML_CSS = (
    "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
    "margin:0;padding:0;background:#f0f2f5;color:#2d3748}"
    ".container{max-width:920px;margin:0 auto;background:#fff;"
    "box-shadow:0 2px 12px rgba(0,0,0,.12)}"
    ".report-header{background:linear-gradient(135deg,#1a237e,#283593);color:#fff;"
    "padding:40px 40px 32px}"
    ".report-header h1{font-size:1.7em;margin:0 0 8px;font-weight:700}"
    ".report-header .meta{font-size:.9em;opacity:.85;line-height:1.8}"
    ".report-header .badge{display:inline-block;background:rgba(255,255,255,.2);"
    "border-radius:4px;padding:2px 8px;margin:2px 4px 2px 0;font-size:.8em}"
    ".body-content{padding:32px 40px 40px}"
    "h2{color:#1a237e;border-bottom:2px solid #e8eaf6;padding-bottom:8px;"
    "margin-top:40px;font-size:1.3em}"
    "h3{color:#37474f;margin-top:24px;font-size:1.05em}"
    "p{line-height:1.7;margin:10px 0}"
    "table{border-collapse:collapse;width:100%;margin:16px 0;font-size:.9em}"
    "thead th{background:#1a237e;color:#fff;padding:10px 12px;text-align:left;font-weight:600}"
    "tbody td{padding:8px 12px;border-bottom:1px solid #e8eaf6}"
    "tbody tr:nth-child(even) td{background:#f5f5ff}"
    "code{background:#e8f5e9;padding:2px 5px;border-radius:3px;"
    "font-family:monospace;font-size:.87em;color:#1b5e20}"
    ".ai-note{background:#f3e5f5;border-left:4px solid #7b1fa2;padding:10px 16px;"
    "margin:12px 0;border-radius:0 4px 4px 0;font-size:.9em;color:#4a148c}"
    ".chart-container{margin:20px 0;text-align:center}"
    ".chart-container img{max-width:100%;border:1px solid #e8eaf6;border-radius:4px}"
    "ul{margin:8px 0;padding-left:24px}"
    "li{margin:4px 0;line-height:1.6}"
    "hr{border:none;border-top:1px solid #e8eaf6;margin:32px 0}"
    ".footer{background:#f5f5f5;padding:16px 40px;color:#9e9e9e;"
    "font-size:.8em;text-align:center;border-top:1px solid #e8eaf6}"
    "em{color:#546e7a}"
    "strong{color:#1a237e}"
)


def render_html_report(sections: dict, ctx: dict, charts: dict | None = None) -> str:
    """Generate a complete standalone HTML report."""
    esc    = _html_lib.escape
    dname  = esc(ctx.get("dataset_name", "Dataset"))
    ver    = esc(ctx.get("datapilot_version", _DATAPILOT_VERSION))
    charts = charts or {}

    # Header badges
    badges: list[str] = []
    if ctx.get("target_col"):
        badges.append(f"<span class='badge'>Target: {esc(str(ctx['target_col']))}</span>")
    if ctx.get("problem_type"):
        badges.append(f"<span class='badge'>{esc(ctx['problem_type'].capitalize())}</span>")
    badges.append(f"<span class='badge'>DataPilot v{ver}</span>")
    if ctx.get("created_at"):
        try:
            dt = datetime.fromisoformat(ctx["created_at"].replace("Z", "+00:00"))
            badges.append(f"<span class='badge'>{esc(dt.strftime('%Y-%m-%d %H:%M UTC'))}</span>")
        except Exception:
            pass

    header_html = (
        "<div class='report-header'>"
        "<h1>AI Data Science Analysis Report</h1>"
        f"<div class='meta'><strong>{dname}</strong><br>"
        + "".join(badges)
        + "</div></div>"
    )

    body_parts: list[str] = []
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
        sec    = sections.get(sec_id, {})
        content = (sec.get("content_md") or "").strip()
        ai_gen  = sec.get("ai_generated", False)

        sec_html = f"<h2>{esc(title)}</h2>"
        if ai_gen:
            sec_html += (
                "<div class='ai-note'>This section was generated by the AI "
                "interpretation layer, grounded in verified evidence.</div>"
            )

        if sec_id == "feature_importance" and charts.get("feature_importance"):
            sec_html += (
                "<div class='chart-container'>"
                f"<img src='data:image/png;base64,{charts['feature_importance']}' "
                "alt='Feature Importance Chart'></div>"
            )
        if sec_id == "machine_learning" and charts.get("model_comparison"):
            sec_html += (
                "<div class='chart-container'>"
                f"<img src='data:image/png;base64,{charts['model_comparison']}' "
                "alt='Model Comparison Chart'></div>"
            )

        sec_html += _md_to_html(content) if content else "<p><em>No data available.</em></p>"
        body_parts.append(sec_html)

    footer_html = (
        f"<div class='footer'>Generated by DataPilot v{ver} — "
        "Evidence-First Generative AI Data Scientist</div>"
    )

    return (
        "<!DOCTYPE html><html lang='en'><head>"
        "<meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>DataPilot Report — {dname}</title>"
        f"<style>{_HTML_CSS}</style>"
        "</head><body>"
        "<div class='container'>"
        + header_html
        + "<div class='body-content'>"
        + "<hr>".join(body_parts)
        + "</div>"
        + footer_html
        + "</div></body></html>"
    )


def _md_to_html(md: str) -> str:
    """Convert Markdown (controlled patterns) to HTML."""
    lines = md.split("\n")
    html_parts: list[str] = []
    i         = 0
    in_list   = False

    while i < len(lines):
        line = lines[i]

        # Close open list if next line isn't a bullet
        if in_list and not line.startswith("- "):
            html_parts.append("</ul>")
            in_list = False

        # Markdown table
        if "|" in line and line.strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            html_parts.append(_md_table_to_html(tbl_lines))
            continue

        if line.strip() in ("---", "***", "___"):
            html_parts.append("<hr>")
            i += 1
            continue

        if line.startswith("### "):
            html_parts.append(f"<h3>{_inline_md(line[4:])}</h3>")
            i += 1
            continue
        if line.startswith("## "):
            html_parts.append(f"<h2>{_inline_md(line[3:])}</h2>")
            i += 1
            continue
        if line.startswith("# "):
            html_parts.append(f"<h1>{_inline_md(line[2:])}</h1>")
            i += 1
            continue

        if line.startswith("- "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{_inline_md(line[2:])}</li>")
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        html_parts.append(f"<p>{_inline_md(line)}</p>")
        i += 1

    if in_list:
        html_parts.append("</ul>")

    return "\n".join(html_parts)


def _inline_md(text: str) -> str:
    """Convert inline Markdown to HTML (bold, italic, code). Input is plain text."""
    text = _html_lib.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def _md_table_to_html(table_lines: list[str]) -> str:
    """Convert Markdown table lines to HTML <table>."""
    if len(table_lines) < 2:
        return ""

    def parse_row(line: str) -> list[str]:
        return [_inline_md(c.strip()) for c in line.strip().strip("|").split("|")]

    header_cells = parse_row(table_lines[0])
    data_rows    = [parse_row(l) for l in table_lines[2:]]

    thead  = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in header_cells) + "</tr></thead>"
    tbody  = "<tbody>" + "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
        for row in data_rows
    ) + "</tbody>"
    return f"<table>{thead}{tbody}</table>"


# ══════════════════════════════════════════════════════════════════════════════
# PDF renderer (reportlab)
# ══════════════════════════════════════════════════════════════════════════════

def render_pdf_report(sections: dict, ctx: dict, charts: dict | None = None) -> bytes | None:
    """
    Generate a PDF report using reportlab.
    Returns PDF bytes, or None if reportlab is unavailable or fails.
    """
    if not _REPORTLAB_AVAILABLE:
        return None
    try:
        return _build_pdf(sections, ctx, charts or {})
    except Exception:
        return None


def _build_pdf(sections: dict, ctx: dict, charts: dict) -> bytes:
    """Internal PDF builder using reportlab Platypus."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=f"DataPilot Report — {ctx.get('dataset_name', 'Dataset')}",
    )

    base = getSampleStyleSheet()

    def _ps(name, parent_name="Normal", **kw) -> ParagraphStyle:
        return ParagraphStyle(name, parent=base[parent_name], **kw)

    title_s   = _ps("RTitle",   "Heading1", fontSize=18, spaceAfter=6,
                    textColor=rl_colors.HexColor("#1a237e"), fontName="Helvetica-Bold")
    h2_s      = _ps("RH2",      "Heading2", fontSize=12, spaceAfter=4, spaceBefore=16,
                    textColor=rl_colors.HexColor("#1a237e"), fontName="Helvetica-Bold")
    h3_s      = _ps("RH3",      "Heading3", fontSize=10, spaceAfter=3, spaceBefore=10,
                    textColor=rl_colors.HexColor("#37474f"), fontName="Helvetica-Bold")
    normal_s  = _ps("RNormal",  "Normal",   fontSize=9,  leading=14, spaceAfter=5)
    meta_s    = _ps("RMeta",    "Normal",   fontSize=8,  textColor=rl_colors.HexColor("#546e7a"), leading=12)
    ai_note_s = _ps("RAINote",  "Normal",   fontSize=8,  textColor=rl_colors.HexColor("#4a148c"),
                    backColor=rl_colors.HexColor("#f3e5f5"),
                    leftIndent=8, rightIndent=8, leading=12)

    flowables: list = []

    # Title
    flowables.append(Paragraph("AI Data Science Analysis Report", title_s))
    flowables.append(Spacer(1, 0.2 * cm))

    meta_items = [f"Dataset: <b>{_html_lib.escape(ctx.get('dataset_name', ''))}</b>"]
    if ctx.get("target_col"):
        meta_items.append(f"Target: {_html_lib.escape(str(ctx['target_col']))}")
    if ctx.get("problem_type"):
        meta_items.append(f"Problem: {ctx['problem_type'].capitalize()}")
    meta_items.append(f"DataPilot v{ctx.get('datapilot_version', _DATAPILOT_VERSION)}")
    if ctx.get("created_at"):
        try:
            dt = datetime.fromisoformat(ctx["created_at"].replace("Z", "+00:00"))
            meta_items.append(dt.strftime("%Y-%m-%d %H:%M UTC"))
        except Exception:
            pass
    flowables.append(Paragraph(" | ".join(meta_items), meta_s))
    flowables.append(HRFlowable(width="100%", thickness=2,
                                color=rl_colors.HexColor("#1a237e"), spaceAfter=14))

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
        sec    = sections.get(sec_id, {})
        content = (sec.get("content_md") or "").strip()
        ai_gen  = sec.get("ai_generated", False)

        flowables.append(Paragraph(title, h2_s))
        flowables.append(HRFlowable(width="100%", thickness=0.4,
                                     color=rl_colors.HexColor("#e8eaf6")))
        if ai_gen:
            flowables.append(Paragraph(
                "AI-generated section, grounded in verified evidence.", ai_note_s
            ))
            flowables.append(Spacer(1, 0.1 * cm))

        if sec_id == "feature_importance" and charts.get("feature_importance"):
            flowables += _pdf_embed_chart(charts["feature_importance"])
        if sec_id == "machine_learning" and charts.get("model_comparison"):
            flowables += _pdf_embed_chart(charts["model_comparison"])

        if content:
            flowables += _md_to_platypus(content, normal_s, h3_s)
        else:
            flowables.append(Paragraph("<i>No data available for this section.</i>", normal_s))

        flowables.append(Spacer(1, 0.25 * cm))

    flowables.append(HRFlowable(width="100%", thickness=0.4,
                                 color=rl_colors.HexColor("#e8eaf6")))
    flowables.append(Paragraph(
        f"Generated by DataPilot v{ctx.get('datapilot_version', _DATAPILOT_VERSION)} — "
        "Evidence-First Generative AI Data Scientist",
        meta_s,
    ))

    doc.build(flowables)
    buf.seek(0)
    return buf.read()


def _pdf_embed_chart(b64_png: str) -> list:
    """Return reportlab flowables for an embedded base64 PNG chart."""
    try:
        img_data = base64.b64decode(b64_png)
        img_buf  = BytesIO(img_data)
        img      = _RLImage(img_buf, width=14 * cm, height=7 * cm)
        return [img, Spacer(1, 0.25 * cm)]
    except Exception:
        return []


def _md_to_platypus(md: str, normal_s, h3_s) -> list:
    """Convert Markdown text to reportlab Platypus flowables."""
    flowables   = []
    lines       = md.split("\n")
    i           = 0
    list_items: list[str] = []

    def flush_list():
        for item in list_items:
            flowables.append(Paragraph(f"• {_pdf_inline(item)}", normal_s))
        list_items.clear()

    while i < len(lines):
        line = lines[i]

        if list_items and not line.startswith("- "):
            flush_list()

        # Table block
        if "|" in line and line.strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            tbl = _md_table_to_platypus(tbl_lines, normal_s)
            if tbl:
                flowables.append(tbl)
                flowables.append(Spacer(1, 0.15 * cm))
            continue

        if line.startswith("### "):
            flowables.append(Paragraph(_pdf_inline(line[4:]), h3_s))
            i += 1
            continue

        if line.startswith("## "):
            flowables.append(Paragraph(_pdf_inline(line[3:]), h3_s))
            i += 1
            continue

        if line.startswith("- "):
            list_items.append(line[2:])
            i += 1
            continue

        if line.strip() in ("---", "***"):
            flowables.append(HRFlowable(width="100%", thickness=0.4,
                                         color=rl_colors.HexColor("#e8eaf6")))
            i += 1
            continue

        if line.strip():
            flowables.append(Paragraph(_pdf_inline(line), normal_s))

        i += 1

    flush_list()
    return flowables


def _pdf_inline(text: str) -> str:
    """Convert inline Markdown to reportlab XML."""
    text = _html_lib.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)
    return text


def _md_table_to_platypus(table_lines: list[str], normal_s) -> Any:
    """Convert Markdown table to a reportlab Table flowable."""
    if len(table_lines) < 2:
        return None
    try:
        cell_s   = ParagraphStyle("TC",  parent=normal_s, fontSize=8, leading=11)
        header_s = ParagraphStyle("TH",  parent=normal_s, fontSize=8, leading=11,
                                  fontName="Helvetica-Bold",
                                  textColor=rl_colors.white)

        def parse_row(line: str) -> list[str]:
            return [c.strip() for c in line.strip().strip("|").split("|")]

        hdr_texts  = parse_row(table_lines[0])
        data_texts = [parse_row(l) for l in table_lines[2:]]

        hdr_row   = [Paragraph(_pdf_inline(c), header_s) for c in hdr_texts]
        data_rows = [[Paragraph(_pdf_inline(c), cell_s) for c in row] for row in data_texts]

        col_count = max(len(hdr_texts), 1)
        col_w     = (14 * cm) / col_count
        tbl       = Table([hdr_row] + data_rows, colWidths=[col_w] * col_count, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#1a237e")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), rl_colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [rl_colors.white, rl_colors.HexColor("#f5f5ff")]),
            ("GRID",         (0, 0), (-1, -1), 0.3, rl_colors.HexColor("#e8eaf6")),
            ("VALIGN",       (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING",   (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ]))
        return tbl
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def generate_report(package: dict, use_ai: bool = True) -> dict:
    """
    Generate the complete AI Data Science Report from an EvidencePackage.

    Parameters
    ----------
    package : EvidencePackage from modules.evidence
    use_ai  : call GenAI layer for executive summary + conclusion (one bounded call)

    Returns
    -------
    {
        "markdown":      str,
        "html":          str,
        "pdf":           bytes | None,
        "sections":      dict,
        "evidence_ids":  list[str],
        "invalid_ids":   list[str],
        "ai_used":       bool,
        "pdf_available": bool,
        "error":         str | None,
    }
    """
    if not package or not package.get("all_items"):
        return {
            "markdown": "", "html": "", "pdf": None, "sections": {},
            "evidence_ids": [], "invalid_ids": [], "ai_used": False,
            "pdf_available": False,
            "error": "No evidence available. Run the analysis pipeline first.",
        }

    ctx         = build_report_context(package)
    narrative   = None
    ai_used     = False
    ai_error    = None
    invalid_ids: list[str] = []

    # One bounded LLM call for executive summary + conclusion
    if use_ai:
        try:
            from modules.genai import is_configured, generate_report_narrative, validate_evidence_ids
            if is_configured():
                result = generate_report_narrative(package)
                if result.get("error"):
                    ai_error = result["error"]
                else:
                    raw_ids = result.get("evidence_ids", [])
                    valid, invalid = validate_evidence_ids(raw_ids, package)
                    result["evidence_ids"] = valid
                    invalid_ids = invalid
                    narrative = result
                    ai_used   = True
        except Exception as exc:
            ai_error = f"AI narrative generation failed: {type(exc).__name__}: {exc}"

    sections = _build_all_sections(ctx, narrative)

    # Generate charts from evidence (no re-computation)
    charts: dict[str, str | None] = {}
    if ctx.get("feat_items"):
        charts["feature_importance"] = _chart_feature_importance_b64(ctx["feat_items"])
    if len(ctx.get("ml_items", [])) >= 2:
        charts["model_comparison"] = _chart_model_comparison_b64(ctx["ml_items"])

    # Collect all cited evidence IDs
    all_cited: set[str] = set()
    for sec in sections.values():
        for eid in sec.get("evidence_ids", []):
            if eid:
                all_cited.add(eid)

    md_str    = render_markdown_report(sections, ctx)
    html_str  = render_html_report(sections, ctx, charts)
    pdf_bytes = render_pdf_report(sections, ctx, charts)

    return {
        "markdown":      md_str,
        "html":          html_str,
        "pdf":           pdf_bytes,
        "sections":      sections,
        "evidence_ids":  sorted(all_cited),
        "invalid_ids":   invalid_ids,
        "ai_used":       ai_used,
        "pdf_available": pdf_bytes is not None,
        "error":         ai_error,
    }


# ── Public helpers for UI ─────────────────────────────────────────────────────

def is_pdf_available() -> bool:
    """Return True if reportlab is installed."""
    return _REPORTLAB_AVAILABLE


def is_chart_available() -> bool:
    """Return True if matplotlib is installed."""
    return _MATPLOTLIB_AVAILABLE
