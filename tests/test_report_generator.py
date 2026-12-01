"""
test_report_generator.py — Tests for modules/report_generator.py
Phase 9

All LLM calls are mocked. No real API calls.

Coverage
--------
- build_report_context: data extraction from EvidencePackage
- Section builders: correct content, available/unavailable states
- render_markdown_report: valid Markdown output with all sections
- render_html_report: valid HTML structure, tables, evidence refs
- render_pdf_report: returns bytes or None gracefully
- generate_report: full pipeline with mocked AI
- Evidence grounding: no fabricated IDs, invalid IDs stripped
- Empty / insufficient states
- No AI API key: deterministic report still works
- Security: injection strings in evidence treated as data
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from modules.report_generator import (
    build_report_context,
    generate_report,
    is_pdf_available,
    is_chart_available,
    render_markdown_report,
    render_html_report,
    render_pdf_report,
    _section_dataset_overview,
    _section_data_quality,
    _section_eda_findings,
    _section_statistical_analysis,
    _section_machine_learning,
    _section_feature_importance,
    _section_limitations,
    _deterministic_executive_summary,
    _deterministic_conclusion,
    _build_all_sections,
    _md_to_html,
    _inline_md,
    _md_table_to_html,
    REPORT_VERSION,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def minimal_package():
    """Minimal EvidencePackage with only dataset items."""
    return {
        "analysis_id": "test_001",
        "metadata": {
            "dataset_name": "telecom_churn",
            "created_at": "2026-09-29T12:00:00Z",
            "datapilot_version": "0.9.0",
            "rows": 7043,
            "cols": 20,
            "target_col": "Churn",
            "problem_type": "classification",
            "classification_type": "binary",
            "numerical_cols": ["tenure", "MonthlyCharges", "TotalCharges"],
            "categorical_cols": ["Contract", "PaymentMethod"],
            "datetime_cols": [],
        },
        "dataset_summary": {
            "rows": 7043, "cols": 20, "memory_mb": 1.2,
            "missing_cells": 11, "missing_pct": 0.01,
            "duplicate_rows": 0,
            "numerical_cols": ["tenure", "MonthlyCharges", "TotalCharges"],
            "categorical_cols": ["Contract", "PaymentMethod"],
            "datetime_cols": [],
        },
        "data_quality": {
            "duplicate_rows": 0, "duplicate_pct": 0.0,
            "constant_cols": [], "high_cardinality_cols": [],
            "total_missing": 11, "total_missing_pct": 0.01,
            "issues": [],
        },
        "all_items": [
            {"id": "dataset_001", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "row_count", "value": 7043,
             "interpretation": "Dataset has 7,043 rows."},
            {"id": "dataset_002", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "column_count", "value": 20,
             "interpretation": "Dataset has 20 columns."},
            {"id": "dataset_003", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "missing_cells", "value": 11,
             "interpretation": "11 missing cells."},
            {"id": "dataset_004", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "duplicate_rows", "value": 0,
             "interpretation": "0 duplicate rows."},
        ],
        "warnings": [], "limitations": [],
        "validation": {"valid": True, "errors": []},
    }


@pytest.fixture
def full_package():
    """Full EvidencePackage with all evidence categories."""
    return {
        "analysis_id": "full_001",
        "metadata": {
            "dataset_name": "churn_data",
            "created_at": "2026-09-29T10:00:00Z",
            "datapilot_version": "0.9.0",
            "rows": 7043, "cols": 20,
            "target_col": "Churn", "problem_type": "classification",
            "classification_type": "binary",
            "numerical_cols": ["tenure", "MonthlyCharges"],
            "categorical_cols": ["Contract"],
            "datetime_cols": [],
        },
        "dataset_summary": {
            "rows": 7043, "cols": 20, "memory_mb": 1.5,
            "missing_cells": 0, "missing_pct": 0.0, "duplicate_rows": 0,
            "numerical_cols": ["tenure", "MonthlyCharges"],
            "categorical_cols": ["Contract"],
            "datetime_cols": [],
        },
        "data_quality": {
            "duplicate_rows": 0, "duplicate_pct": 0.0,
            "constant_cols": [], "high_cardinality_cols": [],
            "total_missing": 0, "total_missing_pct": 0.0,
            "issues": [],
        },
        "all_items": [
            {"id": "dataset_001", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "row_count", "value": 7043},
            {"id": "dataset_002", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "column_count", "value": 20},
            {"id": "dataset_003", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "missing_cells", "value": 0},
            {"id": "dataset_004", "category": "dataset", "priority": "low",
             "source_module": "profiler", "metric": "duplicate_rows", "value": 0},
            {"id": "quality_000", "category": "quality", "priority": "medium",
             "source_module": "cleaner", "severity": "warning",
             "column": "TotalCharges", "message": "0.16% missing values"},
            {"id": "eda_000", "category": "eda", "priority": "medium",
             "source_module": "eda", "finding_type": "correlation",
             "variable_1": "tenure", "variable_2": "MonthlyCharges",
             "value": 0.247, "method": "pearson",
             "interpretation": "Weak positive correlation"},
            {"id": "eda_001", "category": "eda", "priority": "medium",
             "source_module": "eda", "finding_type": "skewness",
             "column": "TotalCharges", "message": "TotalCharges is right-skewed"},
            {"id": "stat_000", "category": "statistical", "priority": "high",
             "source_module": "statistics", "test": "pearson",
             "variable_1": "tenure", "variable_2": "MonthlyCharges",
             "statistic": 0.247, "p_value": 0.001,
             "coefficient": 0.247, "significant": True,
             "interpretation": "Significant positive correlation"},
            {"id": "stat_001", "category": "statistical", "priority": "medium",
             "source_module": "statistics", "test": "chi_square",
             "variable_1": "Contract", "variable_2": "Churn",
             "statistic": 1184.0, "p_value": 1.2e-256,
             "significant": True,
             "interpretation": "Strong association"},
            {"id": "ml_000", "category": "ml", "priority": "high",
             "source_module": "ml_engine", "model_name": "Random Forest",
             "is_best_model": True, "problem_type": "classification",
             "training_samples": 5634, "testing_samples": 1409,
             "metrics": {"accuracy": 0.812, "f1": 0.742, "precision": 0.789, "recall": 0.701},
             "cross_validation": {"n_folds": 5, "scoring": "f1", "mean": 0.735, "std": 0.018}},
            {"id": "ml_001", "category": "ml", "priority": "medium",
             "source_module": "ml_engine", "model_name": "Logistic Regression",
             "is_best_model": False, "problem_type": "classification",
             "metrics": {"accuracy": 0.801, "f1": 0.712}},
            {"id": "feat_000_00", "category": "feature", "priority": "high",
             "source_module": "ml_engine", "model_name": "Random Forest",
             "feature": "tenure", "importance": 0.312, "rank": 1, "is_best_model": True},
            {"id": "feat_000_01", "category": "feature", "priority": "high",
             "source_module": "ml_engine", "model_name": "Random Forest",
             "feature": "MonthlyCharges", "importance": 0.189, "rank": 2, "is_best_model": True},
            {"id": "feat_000_02", "category": "feature", "priority": "medium",
             "source_module": "ml_engine", "model_name": "Random Forest",
             "feature": "Contract", "importance": 0.143, "rank": 3, "is_best_model": True},
        ],
        "warnings": ["Class imbalance detected (26% positive)."],
        "limitations": ["Observational data cannot establish causation."],
        "validation": {"valid": True, "errors": []},
    }


@pytest.fixture
def ctx_full(full_package):
    return build_report_context(full_package)


@pytest.fixture
def ctx_minimal(minimal_package):
    return build_report_context(minimal_package)


# ═══════════════════════════════════════════════════════════════════════════════
# TestBuildReportContext
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildReportContext:
    def test_returns_dict(self, full_package):
        ctx = build_report_context(full_package)
        assert isinstance(ctx, dict)

    def test_extracts_dataset_name(self, full_package):
        ctx = build_report_context(full_package)
        assert ctx["dataset_name"] == "churn_data"

    def test_extracts_rows_cols(self, full_package):
        ctx = build_report_context(full_package)
        assert ctx["rows"] == 7043
        assert ctx["cols"] == 20

    def test_extracts_target_and_problem_type(self, full_package):
        ctx = build_report_context(full_package)
        assert ctx["target_col"] == "Churn"
        assert ctx["problem_type"] == "classification"

    def test_extracts_ml_items(self, full_package):
        ctx = build_report_context(full_package)
        assert len(ctx["ml_items"]) == 2

    def test_extracts_best_model(self, full_package):
        ctx = build_report_context(full_package)
        assert ctx["best_model"] is not None
        assert ctx["best_model"]["model_name"] == "Random Forest"

    def test_extracts_feature_items_for_best_model(self, full_package):
        ctx = build_report_context(full_package)
        assert len(ctx["feat_items"]) == 3
        assert all(f["model_name"] == "Random Forest" for f in ctx["feat_items"])

    def test_extracts_stat_items(self, full_package):
        ctx = build_report_context(full_package)
        assert len(ctx["stat_items"]) == 2

    def test_extracts_eda_items(self, full_package):
        ctx = build_report_context(full_package)
        assert len(ctx["eda_items"]) == 2

    def test_extracts_limitations(self, full_package):
        ctx = build_report_context(full_package)
        assert "Observational data" in ctx["limitations"][0]

    def test_never_raises_on_empty_package(self):
        ctx = build_report_context({})
        assert isinstance(ctx, dict)
        assert ctx["rows"] == 0

    def test_never_raises_on_none(self):
        ctx = build_report_context(None)
        assert isinstance(ctx, dict)


# ═══════════════════════════════════════════════════════════════════════════════
# TestSectionBuilders
# ═══════════════════════════════════════════════════════════════════════════════

class TestSectionDatasetOverview:
    def test_available(self, ctx_full):
        sec = _section_dataset_overview(ctx_full)
        assert sec["available"] is True

    def test_contains_rows(self, ctx_full):
        sec = _section_dataset_overview(ctx_full)
        assert "7,043" in sec["content_md"]

    def test_contains_target(self, ctx_full):
        sec = _section_dataset_overview(ctx_full)
        assert "Churn" in sec["content_md"]

    def test_contains_problem_type(self, ctx_full):
        sec = _section_dataset_overview(ctx_full)
        assert "Classification" in sec["content_md"] or "classification" in sec["content_md"]

    def test_references_dataset_evidence(self, ctx_full):
        sec = _section_dataset_overview(ctx_full)
        assert "dataset_001" in sec["evidence_ids"]


class TestSectionDataQuality:
    def test_no_issues_clean_message(self, ctx_full):
        sec = _section_data_quality(ctx_full)
        assert "No major data quality issues" in sec["content_md"]

    def test_issues_table_rendered(self, ctx_full):
        ctx = dict(ctx_full)
        ctx["quality_issues"] = [
            {"severity": "warning", "type": "missing", "column": "age", "message": "5% missing"}
        ]
        ctx["qual_items"] = [{"id": "quality_000"}]
        sec = _section_data_quality(ctx)
        assert "warning" in sec["content_md"].lower() or "Warning" in sec["content_md"]

    def test_duplicate_rows_mentioned(self, ctx_full):
        ctx = dict(ctx_full)
        ctx["duplicate_rows"] = 100
        sec = _section_data_quality(ctx)
        assert "100" in sec["content_md"]


class TestSectionEDAFindings:
    def test_available_with_eda(self, ctx_full):
        sec = _section_eda_findings(ctx_full)
        assert sec["available"] is True

    def test_unavailable_without_eda(self, ctx_minimal):
        sec = _section_eda_findings(ctx_minimal)
        assert sec["available"] is False

    def test_correlation_table_present(self, ctx_full):
        sec = _section_eda_findings(ctx_full)
        assert "Correlations" in sec["content_md"] or "correlation" in sec["content_md"].lower()

    def test_causation_disclaimer(self, ctx_full):
        sec = _section_eda_findings(ctx_full)
        assert "causation" in sec["content_md"].lower() or "correlation" in sec["content_md"].lower()


class TestSectionStatisticalAnalysis:
    def test_available_with_stats(self, ctx_full):
        sec = _section_statistical_analysis(ctx_full)
        assert sec["available"] is True

    def test_unavailable_without_stats(self, ctx_minimal):
        sec = _section_statistical_analysis(ctx_minimal)
        assert sec["available"] is False

    def test_shows_test_count(self, ctx_full):
        sec = _section_statistical_analysis(ctx_full)
        assert "2" in sec["content_md"]

    def test_shows_significance_count(self, ctx_full):
        sec = _section_statistical_analysis(ctx_full)
        assert "2 significant" in sec["content_md"] or "2**" in sec["content_md"]

    def test_evidence_ids_present(self, ctx_full):
        sec = _section_statistical_analysis(ctx_full)
        assert "stat_000" in sec["evidence_ids"]

    def test_no_causation_claim(self, ctx_full):
        sec = _section_statistical_analysis(ctx_full)
        assert "causation" in sec["content_md"].lower()


class TestSectionMachineLearning:
    def test_available_with_ml(self, ctx_full):
        sec = _section_machine_learning(ctx_full)
        assert sec["available"] is True

    def test_unavailable_without_ml(self, ctx_minimal):
        sec = _section_machine_learning(ctx_minimal)
        assert sec["available"] is False

    def test_best_model_shown(self, ctx_full):
        sec = _section_machine_learning(ctx_full)
        assert "Random Forest" in sec["content_md"]

    def test_metrics_exact_values(self, ctx_full):
        sec = _section_machine_learning(ctx_full)
        assert "0.742" in sec["content_md"] or "0.8120" in sec["content_md"]

    def test_no_overclaim_language(self, ctx_full):
        sec = _section_machine_learning(ctx_full)
        content = sec["content_md"].lower()
        assert "will accurately predict" not in content

    def test_held_out_disclaimer(self, ctx_full):
        sec = _section_machine_learning(ctx_full)
        assert "test" in sec["content_md"].lower() or "held-out" in sec["content_md"].lower()


class TestSectionFeatureImportance:
    def test_available_with_features(self, ctx_full):
        sec = _section_feature_importance(ctx_full)
        assert sec["available"] is True

    def test_unavailable_without_features(self, ctx_minimal):
        sec = _section_feature_importance(ctx_minimal)
        assert sec["available"] is False

    def test_top_feature_present(self, ctx_full):
        sec = _section_feature_importance(ctx_full)
        assert "tenure" in sec["content_md"]

    def test_importance_values_exact(self, ctx_full):
        sec = _section_feature_importance(ctx_full)
        assert "0.312000" in sec["content_md"]

    def test_no_causation_claim(self, ctx_full):
        sec = _section_feature_importance(ctx_full)
        assert "does not imply" in sec["content_md"] or "cause" in sec["content_md"].lower()


class TestSectionLimitations:
    def test_always_available(self, ctx_full):
        sec = _section_limitations(ctx_full)
        assert sec["available"] is True

    def test_contains_package_limitations(self, ctx_full):
        sec = _section_limitations(ctx_full)
        assert "causation" in sec["content_md"].lower()

    def test_adds_structural_limitations_when_missing_stats(self, ctx_minimal):
        sec = _section_limitations(ctx_minimal)
        assert "statistical" in sec["content_md"].lower() or "No statistical" in sec["content_md"]

    def test_extra_limitations_appended(self, ctx_full):
        sec = _section_limitations(ctx_full, extra_limitations=["Custom extra limitation."])
        assert "Custom extra limitation" in sec["content_md"]

    def test_no_duplicate_limitations(self, ctx_full):
        orig_lim = ctx_full["limitations"][0]
        sec = _section_limitations(ctx_full, extra_limitations=[orig_lim])
        count = sec["content_md"].count(orig_lim)
        assert count == 1


# ═══════════════════════════════════════════════════════════════════════════════
# TestDeterministicNarrative
# ═══════════════════════════════════════════════════════════════════════════════

class TestDeterministicNarrative:
    def test_exec_summary_contains_dataset_name(self, ctx_full):
        summary = _deterministic_executive_summary(ctx_full)
        assert "churn_data" in summary

    def test_exec_summary_contains_row_count(self, ctx_full):
        summary = _deterministic_executive_summary(ctx_full)
        assert "7,043" in summary

    def test_exec_summary_contains_best_model_metric(self, ctx_full):
        summary = _deterministic_executive_summary(ctx_full)
        assert "0.742" in summary or "F1" in summary

    def test_conclusion_contains_dataset_name(self, ctx_full):
        conclusion = _deterministic_conclusion(ctx_full)
        assert "churn_data" in conclusion

    def test_conclusion_contains_model_metric(self, ctx_full):
        conclusion = _deterministic_conclusion(ctx_full)
        assert "0.742" in conclusion or "Random Forest" in conclusion

    def test_conclusion_evidence_grounding_note(self, ctx_full):
        conclusion = _deterministic_conclusion(ctx_full)
        assert "Python" in conclusion or "Evidence" in conclusion or "evidence" in conclusion

    def test_minimal_context_does_not_crash(self, ctx_minimal):
        summary = _deterministic_executive_summary(ctx_minimal)
        assert isinstance(summary, str)
        assert len(summary) > 0

        conclusion = _deterministic_conclusion(ctx_minimal)
        assert isinstance(conclusion, str)


# ═══════════════════════════════════════════════════════════════════════════════
# TestMarkdownReport
# ═══════════════════════════════════════════════════════════════════════════════

class TestMarkdownReport:
    def test_returns_string(self, full_package, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        assert isinstance(md, str)
        assert len(md) > 100

    def test_contains_title(self, full_package, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        assert "AI Data Science Analysis Report" in md

    def test_contains_all_headings(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        for heading in ["Executive Summary", "Dataset Overview", "Data Quality",
                        "Exploratory Data", "Statistical", "Machine Learning",
                        "Feature Importance", "Limitations", "Conclusion"]:
            assert heading in md, f"Missing heading: {heading}"

    def test_contains_dataset_name(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        assert "churn_data" in md

    def test_evidence_ids_referenced(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        assert "stat_000" in md or "ml_000" in md

    def test_ai_generated_tag_present_when_narrative(self, ctx_full):
        narrative = {
            "executive_summary": "AI executive summary.",
            "conclusion": "AI conclusion.",
            "evidence_ids": ["stat_000"],
            "limitations": [],
        }
        sections = _build_all_sections(ctx_full, narrative)
        md = render_markdown_report(sections, ctx_full)
        assert "AI-generated" in md

    def test_version_in_footer(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        assert "DataPilot" in md


# ═══════════════════════════════════════════════════════════════════════════════
# TestHTMLReport
# ═══════════════════════════════════════════════════════════════════════════════

class TestHTMLReport:
    def test_returns_string(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert isinstance(html, str)

    def test_valid_html_structure(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "<!DOCTYPE html>" in html
        assert "<html" in html
        assert "</html>" in html
        assert "<head>" in html
        assert "<body>" in html

    def test_contains_title(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "AI Data Science Analysis Report" in html

    def test_contains_dataset_name(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "churn_data" in html

    def test_contains_css(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "<style>" in html

    def test_tables_rendered(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "<table>" in html

    def test_standalone_no_external_resources(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        html = render_html_report(sections, ctx_full)
        assert "http://" not in html
        assert "https://" not in html

    def test_html_escape_in_dataset_name(self, ctx_full):
        ctx = dict(ctx_full)
        ctx["dataset_name"] = "data<script>alert(1)</script>"
        sections = _build_all_sections(ctx, None)
        html = render_html_report(sections, ctx)
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_chart_embedded_when_provided(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        charts = {"feature_importance": "abc123base64=="}
        html = render_html_report(sections, ctx_full, charts=charts)
        assert "data:image/png;base64,abc123base64==" in html


# ═══════════════════════════════════════════════════════════════════════════════
# TestPDFReport
# ═══════════════════════════════════════════════════════════════════════════════

class TestPDFReport:
    def test_returns_bytes_or_none(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        result = render_pdf_report(sections, ctx_full)
        assert result is None or isinstance(result, bytes)

    def test_pdf_bytes_non_empty(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        result = render_pdf_report(sections, ctx_full)
        if result is not None:
            assert len(result) > 100

    def test_pdf_starts_with_pdf_header(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        result = render_pdf_report(sections, ctx_full)
        if result is not None:
            assert result[:4] == b"%PDF"

    def test_never_raises(self, ctx_full):
        # Even with malformed sections, must not raise
        result = render_pdf_report({}, {})
        assert result is None or isinstance(result, bytes)

    def test_is_pdf_available_bool(self):
        assert isinstance(is_pdf_available(), bool)

    def test_is_chart_available_bool(self):
        assert isinstance(is_chart_available(), bool)


# ═══════════════════════════════════════════════════════════════════════════════
# TestMarkdownToHTML
# ═══════════════════════════════════════════════════════════════════════════════

class TestMarkdownToHTML:
    def test_heading_h2(self):
        assert "<h2>" in _md_to_html("## Section Title")
        assert "Section Title" in _md_to_html("## Section Title")

    def test_heading_h3(self):
        assert "<h3>" in _md_to_html("### Sub-section")

    def test_bold_inline(self):
        html = _inline_md("**bold text**")
        assert "<strong>bold text</strong>" in html

    def test_italic_inline(self):
        html = _inline_md("*italic text*")
        assert "<em>italic text</em>" in html

    def test_code_inline(self):
        html = _inline_md("`code_value`")
        assert "<code>code_value</code>" in html

    def test_html_escape_in_inline(self):
        html = _inline_md("<script>")
        assert "<script>" not in html
        assert "&lt;script&gt;" in html

    def test_table_conversion(self):
        table_lines = [
            "| A | B |",
            "|---|---|",
            "| 1 | 2 |",
        ]
        html = _md_table_to_html(table_lines)
        assert "<table>" in html
        assert "<th>" in html
        assert "<td>" in html
        assert "A" in html and "B" in html

    def test_hr_conversion(self):
        assert "<hr>" in _md_to_html("---")

    def test_bullet_list(self):
        html = _md_to_html("- item one\n- item two")
        assert "<ul>" in html
        assert "<li>" in html
        assert "item one" in html


# ═══════════════════════════════════════════════════════════════════════════════
# TestGenerateReport
# ═══════════════════════════════════════════════════════════════════════════════

class TestGenerateReport:
    def _mock_narrative(self):
        return {
            "executive_summary": "AI executive summary content.",
            "conclusion": "AI conclusion content.",
            "evidence_ids": ["stat_000", "ml_000"],
            "limitations": [],
            "error": None,
        }

    def test_returns_dict(self, full_package):
        with patch("modules.genai.is_configured", return_value=False):
            result = generate_report(full_package, use_ai=False)
        assert isinstance(result, dict)

    def test_required_keys_present(self, full_package):
        result = generate_report(full_package, use_ai=False)
        for key in ("markdown", "html", "pdf", "sections",
                    "evidence_ids", "invalid_ids", "ai_used", "pdf_available"):
            assert key in result, f"Missing key: {key}"

    def test_markdown_non_empty(self, full_package):
        result = generate_report(full_package, use_ai=False)
        assert len(result["markdown"]) > 100

    def test_html_non_empty(self, full_package):
        result = generate_report(full_package, use_ai=False)
        assert "<!DOCTYPE html>" in result["html"]

    def test_ai_used_false_when_no_api_key(self, full_package):
        with patch("modules.genai.is_configured", return_value=False):
            result = generate_report(full_package, use_ai=True)
        assert result["ai_used"] is False

    def test_ai_used_true_when_configured(self, full_package):
        mock_narrative = self._mock_narrative()
        with patch("modules.genai.is_configured", return_value=True), \
             patch("modules.genai.generate_report_narrative",
                   return_value=mock_narrative), \
             patch("modules.genai.validate_evidence_ids",
                   return_value=(["stat_000", "ml_000"], [])):
            result = generate_report(full_package, use_ai=True)
        assert result["ai_used"] is True

    def test_ai_error_falls_back_gracefully(self, full_package):
        mock_narrative = {
            "executive_summary": "", "conclusion": "",
            "evidence_ids": [], "limitations": [],
            "error": "API key invalid.",
        }
        with patch("modules.genai.is_configured", return_value=True), \
             patch("modules.genai.generate_report_narrative",
                   return_value=mock_narrative):
            result = generate_report(full_package, use_ai=True)
        assert result["ai_used"] is False
        assert result["error"] == "API key invalid."
        # Deterministic sections must still be present
        assert len(result["markdown"]) > 100

    def test_empty_package_returns_error(self):
        result = generate_report({})
        assert result["error"] is not None
        assert result["markdown"] == ""

    def test_none_package_returns_error(self):
        result = generate_report(None)
        assert result["error"] is not None

    def test_invalid_evidence_ids_stripped(self, full_package):
        mock_narrative = {
            "executive_summary": "Summary.",
            "conclusion": "Conclusion.",
            "evidence_ids": ["stat_000", "FAKE_ID_999"],
            "limitations": [],
            "error": None,
        }
        with patch("modules.genai.is_configured", return_value=True), \
             patch("modules.genai.generate_report_narrative",
                   return_value=mock_narrative), \
             patch("modules.genai.validate_evidence_ids",
                   return_value=(["stat_000"], ["FAKE_ID_999"])):
            result = generate_report(full_package, use_ai=True)
        assert "FAKE_ID_999" in result["invalid_ids"]
        assert "FAKE_ID_999" not in result["evidence_ids"]


# ═══════════════════════════════════════════════════════════════════════════════
# TestEvidenceGrounding
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvidenceGrounding:
    def test_dataset_values_come_from_evidence(self, full_package, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        # Row count must match evidence exactly
        assert "7,043" in md

    def test_ml_metrics_exact_from_evidence(self, full_package, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        # F1 must be exactly 0.742 from evidence
        assert "0.742" in md

    def test_stat_pvalue_exact_from_evidence(self, full_package, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        md = render_markdown_report(sections, ctx_full)
        # P-value must be present from stat_000
        assert "0.001" in md or "stat_000" in md

    def test_no_dataset_rows_sent_to_claude(self, full_package):
        """generate_report_narrative must only receive evidence, not raw data."""
        captured_args = {}
        mock_narrative = {
            "executive_summary": "Summary.", "conclusion": "Conclusion.",
            "evidence_ids": [], "limitations": [], "error": None,
        }

        def mock_narrative_fn(package):
            # Verify package is the EvidencePackage, not a DataFrame
            captured_args["package"] = package
            return mock_narrative

        with patch("modules.genai.is_configured", return_value=True), \
             patch("modules.genai.generate_report_narrative",
                   side_effect=mock_narrative_fn), \
             patch("modules.genai.validate_evidence_ids",
                   return_value=([], [])):
            generate_report(full_package, use_ai=True)

        # The package passed to narrative should have evidence items, not raw rows
        pkg = captured_args.get("package", {})
        assert "all_items" in pkg
        assert "df" not in pkg   # raw dataframe must not be passed


# ═══════════════════════════════════════════════════════════════════════════════
# TestEmptyAndInsufficientStates
# ═══════════════════════════════════════════════════════════════════════════════

class TestEmptyAndInsufficientStates:
    def test_no_ml_section_graceful(self, minimal_package):
        result = generate_report(minimal_package, use_ai=False)
        assert "No machine-learning analysis" in result["markdown"]
        assert result["error"] is None or result["markdown"]

    def test_no_stats_section_graceful(self, minimal_package):
        result = generate_report(minimal_package, use_ai=False)
        assert "No statistical" in result["markdown"]

    def test_no_eda_section_graceful(self, minimal_package):
        result = generate_report(minimal_package, use_ai=False)
        assert "No EDA" in result["markdown"] or "Exploration" in result["markdown"]

    def test_empty_package_error_message(self):
        result = generate_report({"all_items": []})
        assert result["error"] is not None

    def test_sections_dict_present_in_result(self, minimal_package):
        result = generate_report(minimal_package, use_ai=False)
        assert isinstance(result["sections"], dict)
        assert "dataset_overview" in result["sections"]


# ═══════════════════════════════════════════════════════════════════════════════
# TestSecurity
# ═══════════════════════════════════════════════════════════════════════════════

class TestSecurity:
    def test_injection_string_escaped_in_html(self, minimal_package):
        """Dataset values with HTML/script injection must be escaped."""
        pkg = dict(minimal_package)
        pkg["metadata"] = dict(pkg["metadata"])
        pkg["metadata"]["dataset_name"] = "<script>alert('XSS')</script>"
        result = generate_report(pkg, use_ai=False)
        assert "<script>" not in result["html"]

    def test_injection_string_in_column_name_escaped(self, minimal_package):
        pkg = dict(minimal_package)
        pkg["metadata"] = dict(pkg["metadata"])
        pkg["metadata"]["numerical_cols"] = ["<img onerror=alert(1)>"]
        ctx = build_report_context(pkg)
        sec = _section_dataset_overview(ctx)
        html = _md_to_html(sec["content_md"])
        assert "<img" not in html

    def test_injection_in_evidence_message_escaped(self, minimal_package):
        pkg = dict(minimal_package)
        pkg["all_items"] = [
            {"id": "quality_000", "category": "quality", "priority": "medium",
             "source_module": "cleaner", "severity": "warning",
             "column": "col1", "message": "<script>evil()</script>"},
        ]
        pkg["data_quality"] = {
            "issues": [{"severity": "warning", "type": "missing",
                        "column": "col1", "message": "<script>evil()</script>"}],
            "constant_cols": [], "high_cardinality_cols": [],
            "duplicate_rows": 0, "duplicate_pct": 0.0,
            "total_missing": 0, "total_missing_pct": 0.0,
        }
        ctx = build_report_context(pkg)
        sec = _section_data_quality(ctx)
        html = render_html_report(
            _build_all_sections(ctx, None), ctx
        )
        assert "<script>evil()" not in html


# ═══════════════════════════════════════════════════════════════════════════════
# TestGenerateReportNarrative (genai.py)
# ═══════════════════════════════════════════════════════════════════════════════

class TestGenerateReportNarrative:
    """Tests for the genai.generate_report_narrative function."""

    @pytest.fixture
    def pkg(self, full_package):
        return full_package

    def test_returns_dict(self, pkg):
        from modules.genai import generate_report_narrative
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch("modules.genai.get_client") as mock_client:
                mock_resp = MagicMock()
                mock_resp.content = [MagicMock(text=json.dumps({
                    "executive_summary": "The dataset has 7043 rows.",
                    "conclusion": "Analysis complete.",
                    "evidence_ids": ["stat_000"],
                    "limitations": [],
                }))]
                mock_client.return_value.messages.create.return_value = mock_resp
                result = generate_report_narrative(pkg)
        assert isinstance(result, dict)
        assert "executive_summary" in result
        assert "conclusion" in result

    def test_required_keys_present(self, pkg):
        from modules.genai import generate_report_narrative
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch("modules.genai.get_client") as mock_client:
                mock_resp = MagicMock()
                mock_resp.content = [MagicMock(text=json.dumps({
                    "executive_summary": "Summary.",
                    "conclusion": "Conclusion.",
                    "evidence_ids": [],
                    "limitations": [],
                }))]
                mock_client.return_value.messages.create.return_value = mock_resp
                result = generate_report_narrative(pkg)
        for key in ("executive_summary", "conclusion", "evidence_ids", "limitations", "error"):
            assert key in result

    def test_api_failure_returns_error(self, pkg):
        from modules.genai import generate_report_narrative
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with patch.dict(os.environ, env, clear=True):
            result = generate_report_narrative(pkg)
        assert result["error"] is not None

    def test_empty_package_returns_error(self):
        from modules.genai import generate_report_narrative
        result = generate_report_narrative({})
        assert result["error"] is not None

    def test_malformed_json_response_graceful(self, pkg):
        from modules.genai import generate_report_narrative
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch("modules.genai.get_client") as mock_client:
                mock_resp = MagicMock()
                mock_resp.content = [MagicMock(text="This is not JSON at all")]
                mock_client.return_value.messages.create.return_value = mock_resp
                result = generate_report_narrative(pkg)
        assert isinstance(result, dict)
        # Should not crash; executive_summary may be empty
        assert "executive_summary" in result


# ═══════════════════════════════════════════════════════════════════════════════
# TestReportVersion
# ═══════════════════════════════════════════════════════════════════════════════

class TestReportVersion:
    def test_report_version_constant(self):
        assert REPORT_VERSION == "1.0"

    def test_pdf_and_chart_availability_are_bool(self):
        assert isinstance(is_pdf_available(), bool)
        assert isinstance(is_chart_available(), bool)


# ═══════════════════════════════════════════════════════════════════════════════
# TestBuildAllSections
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildAllSections:
    def test_all_section_keys_present(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        for key in ("header", "executive_summary", "dataset_overview", "data_quality",
                    "eda_findings", "statistical_analysis", "machine_learning",
                    "feature_importance", "limitations", "conclusion",
                    "evidence_references"):
            assert key in sections, f"Missing section: {key}"

    def test_ai_narrative_used_when_provided(self, ctx_full):
        narrative = {
            "executive_summary": "Custom AI executive summary.",
            "conclusion": "Custom AI conclusion.",
            "evidence_ids": ["stat_000"],
            "limitations": [],
        }
        sections = _build_all_sections(ctx_full, narrative)
        assert sections["executive_summary"]["ai_generated"] is True
        assert "Custom AI executive summary" in sections["executive_summary"]["content_md"]

    def test_deterministic_when_no_narrative(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        assert sections["executive_summary"]["ai_generated"] is False
        assert len(sections["executive_summary"]["content_md"]) > 0

    def test_evidence_references_collected(self, ctx_full):
        sections = _build_all_sections(ctx_full, None)
        ev_refs = sections["evidence_references"]
        assert ev_refs["available"] is True
        assert len(ev_refs["evidence_ids"]) > 0


class TestNonNumericMLMetrics:
    def test_section_ml_formats_non_numeric_metadata_safely(self):
        ctx = {
            "target_col": "Passed",
            "problem_type": "classification",
            "ml_items": [
                {
                    "id": "ml_000",
                    "category": "ml",
                    "model_name": "Logistic Regression",
                    "problem_type": "classification",
                    "training_samples": 16,
                    "testing_samples": 4,
                    "is_best_model": True,
                    "metrics": {
                        "accuracy": 1.0,
                        "f1": 1.0,
                        "averaging": "binary",
                        "is_calibrated": False,
                        "roc_auc": float("nan"),
                        "note": None,
                    },
                }
            ],
            "best_model": {
                "id": "ml_000",
                "category": "ml",
                "model_name": "Logistic Regression",
                "training_samples": 16,
                "testing_samples": 4,
                "metrics": {
                    "accuracy": 1.0,
                    "f1": 1.0,
                    "averaging": "binary",
                    "is_calibrated": False,
                    "roc_auc": float("nan"),
                    "note": None,
                },
            },
        }
        sec = _section_machine_learning(ctx)
        assert sec["available"] is True
        assert sec["evidence_ids"] == ["ml_000"]
        assert "**AVERAGING** = binary" in sec["content_md"]
        assert "**IS_CALIBRATED** = False" in sec["content_md"]
        assert "**ROC_AUC** = N/A" in sec["content_md"]
        assert "**ACCURACY** = 1.0000" in sec["content_md"]

    def test_generate_report_dataset_stats_and_ml_classification(self):
        import pandas as pd
        from modules.profiler import profile_dataset
        from modules.statistics import auto_statistical_analysis
        from modules.ml_engine import run_ml_experiment
        from modules.evidence import build_evidence_package, get_session_from_state

        df = pd.read_csv("data/student_performance.csv")
        profile = profile_dataset(df)
        stats_results = auto_statistical_analysis(df, profile)
        ml_results = run_ml_experiment(
            df=df,
            profile=profile,
            target_col="Passed",
            config={"test_size": 0.2, "random_state": 42, "run_cv": False},
        )
        package = build_evidence_package(
            get_session_from_state(
                {
                    "df": df,
                    "profile": profile,
                    "filename": "student_performance.csv",
                    "stats_results": stats_results,
                    "ml_results": ml_results,
                }
            )
        )

        result = generate_report(package, use_ai=False)
        assert result["error"] is None
        assert "Machine Learning Analysis" in result["markdown"]
        assert "**AVERAGING** = binary" in result["markdown"]
        assert "<html" in result["html"].lower()
        assert len(result["evidence_ids"]) > 0
