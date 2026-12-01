"""
test_evidence.py — Comprehensive tests for modules/evidence.py
Phase 6 — DataPilot v0.6.0
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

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
    _build_dataset_items,
    _build_eda_items,
    _build_ml_items,
    _build_quality_items,
    _build_statistical_items,
    build_evidence_package,
    create_analysis_session,
    filter_by_priority,
    get_evidence_for_question,
    get_llm_context,
    get_session_from_state,
    safe_serialize,
    to_json,
    validate_evidence_package,
)


# ===========================================================================
# Shared fixtures
# ===========================================================================

PROFILE_FIXTURE = {
    "shape": {"rows": 1000, "cols": 5},
    "memory_mb": 0.5,
    "duplicate_rows": 10,
    "missing": {
        "total_cells": 5000,
        "missing_cells": 20,
        "missing_pct": 0.4,
        "per_column": {
            "age": {"count": 10, "pct": 1.0},
            "income": {"count": 10, "pct": 1.0},
        },
    },
    "numerical_cols": ["age", "income", "score"],
    "categorical_cols": ["gender", "region"],
    "datetime_cols": [],
    "columns": {
        "age": {"dtype": "float64", "kind": "f", "missing_count": 10, "missing_pct": 1.0, "unique_count": 80},
        "income": {"dtype": "float64", "kind": "f", "missing_count": 10, "missing_pct": 1.0, "unique_count": 500},
    },
}

PROFILE_LARGE_MISSING = {
    "shape": {"rows": 1000, "cols": 5},
    "memory_mb": 0.5,
    "duplicate_rows": 0,
    "missing": {
        "total_cells": 5000,
        "missing_cells": 500,
        "missing_pct": 10.0,
        "per_column": {},
    },
    "numerical_cols": ["age"],
    "categorical_cols": [],
    "datetime_cols": [],
    "columns": {},
}

QUALITY_FIXTURE = {
    "duplicate_rows": 5,
    "duplicate_pct": 0.5,
    "constant_cols": ["const_col"],
    "high_cardinality_cols": ["id_col"],
    "missing": {"total_missing": 20, "total_pct": 0.4},
    "issues": [
        {"type": "info_issue", "column": None, "message": "An informational note.", "severity": "info"},
        {"type": "warning_issue", "column": "age", "message": "Age has missing values.", "severity": "warning"},
        {"type": "error_issue", "column": "income", "message": "Income is highly skewed.", "severity": "error"},
    ],
}

EDA_FIXTURE = {
    "numerical": {
        "age": {"mean": 35.0, "median": 34.0, "std": 10.0, "min": 18.0, "max": 90.0,
                "q1": 25.0, "q3": 45.0, "iqr": 20.0, "skewness": 0.3, "outlier_count": 5,
                "outlier_pct": 0.5, "non_null_count": 990},
    },
    "categorical": {},
    "correlation": {
        "pearson": {
            "matrix": {"age": {"income": 0.75}},
            "strong_pairs": [
                {
                    "type": "correlation",
                    "variable_1": "age",
                    "variable_2": "income",
                    "method": "pearson",
                    "value": 0.75,
                    "interpretation": "Strong positive correlation between age and income.",
                }
            ],
        },
        "spearman": {
            "matrix": {"age": {"income": 0.72}},
            "strong_pairs": [],
        },
    },
    "insights": [
        {
            "type": "outlier",
            "severity": "warning",
            "column": "age",
            "message": "Age has 5 outliers.",
            "evidence": {"outlier_count": 5},
        },
        {
            "type": "skewness",
            "severity": "info",
            "column": "income",
            "message": "Income is slightly right-skewed.",
            "evidence": {"skewness": 1.5},
        },
    ],
}

STATISTICS_FIXTURE = {
    "alpha": 0.05,
    "correction": "bonferroni",
    "n_tests": 2,
    "pearson": [
        {
            "test": "pearson",
            "variable_1": "age",
            "variable_2": "income",
            "statistic": 12.5,
            "p_value": 0.001,
            "p_value_corrected": 0.002,
            "sample_size": 990,
            "alpha": 0.05,
            "significant": True,
            "significant_corrected": True,
            "interpretation": "Significant positive correlation.",
            "coefficient": 0.75,
            "warnings": [],
            "limitations": "Assumes normality.",
            "error": None,
        }
    ],
    "spearman": [],
    "chi_square": [],
    "ttest": [
        {
            "test": "ttest",
            "variable_1": "income",
            "variable_2": "gender",
            "statistic": 1.2,
            "p_value": 0.23,
            "p_value_corrected": 0.46,
            "sample_size": 500,
            "alpha": 0.05,
            "significant": False,
            "significant_corrected": False,
            "interpretation": "No significant difference in income by gender.",
            "group_names": ["M", "F"],
            "group_sizes": [250, 250],
            "group_means": [50000.0, 48000.0],
            "warnings": [],
            "limitations": "Assumes equal variance.",
            "error": None,
        }
    ],
    "anova": [],
    "findings": [],
}

ML_FIXTURE = {
    "target_col": "income",
    "problem_type": "regression",
    "classification_type": None,
    "features": {
        "numerical": ["age", "score"],
        "categorical": ["gender"],
        "excluded": [],
        "total": 3,
    },
    "split": {
        "train_size": 800,
        "test_size": 200,
        "total_size": 1000,
        "test_ratio": 0.2,
        "random_state": 42,
        "stratified": False,
    },
    "config": {"cv_folds": 5, "run_cv": True},
    "class_imbalance": {"imbalanced": False, "minority_class": None, "minority_fraction": None,
                        "class_counts": {}, "warning": None},
    "model_results": [
        {
            "model_name": "LinearRegression",
            "problem_type": "regression",
            "training_samples": 800,
            "testing_samples": 200,
            "skipped": False,
            "skip_reason": None,
            "error": None,
            "warnings": [],
            "metrics": {"mae": 5000.0, "mse": 40000000.0, "rmse": 6324.5, "r2": 0.65},
            "feature_importance": [
                {"feature": "age", "importance": 0.50},
                {"feature": "score", "importance": 0.30},
                {"feature": "gender", "importance": 0.20},
            ],
            "cross_validation": {"scores": [0.63, 0.65, 0.66, 0.64, 0.67],
                                  "mean": 0.65, "std": 0.015, "scoring": "r2", "n_folds": 5, "error": None},
            "predictions": {"y_true": [1, 2], "y_pred": [1.1, 1.9]},
            "confusion_matrix": None,
            "classification_report": None,
        },
        {
            "model_name": "RandomForestRegressor",
            "problem_type": "regression",
            "training_samples": 800,
            "testing_samples": 200,
            "skipped": False,
            "skip_reason": None,
            "error": None,
            "warnings": [],
            "metrics": {"mae": 4500.0, "mse": 35000000.0, "rmse": 5916.1, "r2": 0.72},
            "feature_importance": [
                {"feature": "age", "importance": 0.55},
                {"feature": "score", "importance": 0.28},
                {"feature": "gender", "importance": 0.17},
            ],
            "cross_validation": {"scores": [0.70, 0.71, 0.73, 0.72, 0.74],
                                  "mean": 0.72, "std": 0.014, "scoring": "r2", "n_folds": 5, "error": None},
            "predictions": {"y_true": [1, 2], "y_pred": [1.05, 2.02]},
            "confusion_matrix": None,
            "classification_report": None,
        },
        {
            "model_name": "SkippedModel",
            "problem_type": "regression",
            "training_samples": 0,
            "testing_samples": 0,
            "skipped": True,
            "skip_reason": "Insufficient data",
            "error": None,
            "warnings": [],
            "metrics": {},
            "feature_importance": [],
            "cross_validation": None,
            "predictions": {"y_true": [], "y_pred": []},
            "confusion_matrix": None,
            "classification_report": None,
        },
    ],
    "best_model": "RandomForestRegressor",
    "best_metric": "r2",
    "warnings": ["Dataset is small; results may not generalise."],
    "error": None,
}


def _make_full_session() -> dict:
    session = create_analysis_session("test_dataset")
    session["profile"] = PROFILE_FIXTURE
    session["quality"] = QUALITY_FIXTURE
    session["eda"] = EDA_FIXTURE
    session["statistics"] = STATISTICS_FIXTURE
    session["ml_experiment"] = ML_FIXTURE
    return session


# ===========================================================================
# TestSafeSerialize
# ===========================================================================

class TestSafeSerialize:
    def test_none_passthrough(self):
        assert safe_serialize(None) is None

    def test_python_float_passthrough(self):
        assert safe_serialize(3.14) == 3.14

    def test_nan_to_none(self):
        assert safe_serialize(float("nan")) is None

    def test_inf_to_none(self):
        assert safe_serialize(float("inf")) is None

    def test_neg_inf_to_none(self):
        assert safe_serialize(float("-inf")) is None

    def test_numpy_int(self):
        val = safe_serialize(np.int64(42))
        assert val == 42
        assert isinstance(val, int)

    def test_numpy_float(self):
        val = safe_serialize(np.float64(3.14))
        assert abs(val - 3.14) < 1e-6
        assert isinstance(val, float)

    def test_numpy_bool(self):
        val = safe_serialize(np.bool_(True))
        assert val is True
        assert isinstance(val, bool)

    def test_numpy_nan(self):
        assert safe_serialize(np.float64("nan")) is None

    def test_numpy_array(self):
        arr = np.array([1, 2, 3])
        result = safe_serialize(arr)
        assert result == [1, 2, 3]
        assert isinstance(result, list)

    def test_dict_recursive(self):
        d = {"a": np.int32(5), "b": float("nan")}
        result = safe_serialize(d)
        assert result["a"] == 5
        assert result["b"] is None

    def test_list_recursive(self):
        lst = [np.float32(1.5), float("inf"), 3]
        result = safe_serialize(lst)
        assert abs(result[0] - 1.5) < 1e-4
        assert result[1] is None
        assert result[2] == 3

    def test_nested_dict_with_numpy(self):
        d = {"outer": {"inner": np.int64(100)}}
        result = safe_serialize(d)
        assert result["outer"]["inner"] == 100

    def test_pandas_timestamp(self):
        ts = pd.Timestamp("2024-01-15 12:00:00")
        result = safe_serialize(ts)
        assert isinstance(result, str)
        assert "2024-01-15" in result

    def test_pandas_nat(self):
        result = safe_serialize(pd.NaT)
        assert result is None


# ===========================================================================
# TestCreateAnalysisSession
# ===========================================================================

class TestCreateAnalysisSession:
    def test_creates_session_with_analysis_id(self):
        s = create_analysis_session("my_dataset")
        assert "analysis_id" in s
        assert s["analysis_id"] is not None

    def test_analysis_id_is_string(self):
        s = create_analysis_session("my_dataset")
        assert isinstance(s["analysis_id"], str)
        assert len(s["analysis_id"]) == 8

    def test_dataset_name_stored(self):
        s = create_analysis_session("my_dataset")
        assert s["dataset_name"] == "my_dataset"

    def test_all_result_fields_none(self):
        s = create_analysis_session("my_dataset")
        for field in ("profile", "quality", "eda", "statistics", "ml_experiment"):
            assert s[field] is None

    def test_created_at_is_iso_string(self):
        s = create_analysis_session("my_dataset")
        ts = s["created_at"]
        assert isinstance(ts, str)
        # Parse to verify it is valid ISO
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        assert parsed.year >= 2024


# ===========================================================================
# TestBuildDatasetItems
# ===========================================================================

class TestBuildDatasetItems:
    def _get_dataset_items(self, profile):
        return _build_dataset_items(profile)

    def test_dataset_items_created(self):
        items = self._get_dataset_items(PROFILE_FIXTURE)
        assert len(items) == 6

    def test_row_count_item(self):
        items = self._get_dataset_items(PROFILE_FIXTURE)
        row_item = next(i for i in items if i["metric"] == "row_count")
        assert row_item["value"] == 1000
        assert row_item["id"] == "dataset_001"
        assert row_item["category"] == CATEGORY_DATASET

    def test_missing_item_priority_low_when_small(self):
        items = self._get_dataset_items(PROFILE_FIXTURE)  # 0.4% missing
        missing_item = next(i for i in items if i["metric"] == "missing_cells")
        assert missing_item["priority"] == PRIORITY_LOW

    def test_missing_item_priority_medium_when_large(self):
        items = self._get_dataset_items(PROFILE_LARGE_MISSING)  # 10% missing
        missing_item = next(i for i in items if i["metric"] == "missing_cells")
        assert missing_item["priority"] == PRIORITY_MEDIUM

    def test_duplicate_item_priority_medium_when_nonzero(self):
        items = self._get_dataset_items(PROFILE_FIXTURE)  # 10 duplicates
        dup_item = next(i for i in items if i["metric"] == "duplicate_rows")
        assert dup_item["priority"] == PRIORITY_MEDIUM

    def test_all_dataset_items_have_required_fields(self):
        items = self._get_dataset_items(PROFILE_FIXTURE)
        required = {"id", "category", "priority", "source_module", "metric", "value", "interpretation"}
        for item in items:
            assert required.issubset(item.keys()), f"Item {item.get('id')} missing fields"


# ===========================================================================
# TestBuildQualityItems
# ===========================================================================

class TestBuildQualityItems:
    def test_quality_items_created(self):
        items, _ = _build_quality_items(QUALITY_FIXTURE)
        assert len(items) == 3

    def test_warning_items_have_medium_priority(self):
        items, _ = _build_quality_items(QUALITY_FIXTURE)
        for item in items:
            if item["severity"] in ("warning", "error"):
                assert item["priority"] == PRIORITY_MEDIUM

    def test_info_items_have_low_priority(self):
        items, _ = _build_quality_items(QUALITY_FIXTURE)
        for item in items:
            if item["severity"] == "info":
                assert item["priority"] == PRIORITY_LOW

    def test_quality_warnings_collected(self):
        _, warnings = _build_quality_items(QUALITY_FIXTURE)
        # Should have warning and error messages
        assert len(warnings) == 2
        assert "Age has missing values." in warnings
        assert "Income is highly skewed." in warnings


# ===========================================================================
# TestBuildEdaItems
# ===========================================================================

class TestBuildEdaItems:
    def test_eda_items_created(self):
        items = _build_eda_items(EDA_FIXTURE)
        assert len(items) > 0

    def test_correlation_items_present(self):
        items = _build_eda_items(EDA_FIXTURE)
        corr_items = [i for i in items if i.get("finding_type") == "correlation"]
        assert len(corr_items) >= 1

    def test_insight_items_present(self):
        items = _build_eda_items(EDA_FIXTURE)
        insight_items = [i for i in items if i.get("finding_type") != "correlation"]
        assert len(insight_items) == 2

    def test_eda_items_have_required_fields(self):
        items = _build_eda_items(EDA_FIXTURE)
        required = {"id", "category", "priority", "source_module", "finding_type"}
        for item in items:
            assert required.issubset(item.keys()), f"EDA item {item.get('id')} missing fields"


# ===========================================================================
# TestBuildStatisticalItems
# ===========================================================================

class TestBuildStatisticalItems:
    def test_statistical_items_created(self):
        items, _ = _build_statistical_items(STATISTICS_FIXTURE)
        assert len(items) == 2  # pearson + ttest

    def test_significant_item_has_high_priority(self):
        items, _ = _build_statistical_items(STATISTICS_FIXTURE)
        pearson_item = next(i for i in items if i["test"] == "pearson")
        assert pearson_item["priority"] == PRIORITY_HIGH

    def test_nonsignificant_item_has_medium_priority(self):
        items, _ = _build_statistical_items(STATISTICS_FIXTURE)
        ttest_item = next(i for i in items if i["test"] == "ttest")
        assert ttest_item["priority"] == PRIORITY_MEDIUM

    def test_error_results_excluded(self):
        stats_with_error = {
            "alpha": 0.05,
            "correction": None,
            "n_tests": 1,
            "pearson": [
                {
                    "test": "pearson",
                    "variable_1": "a",
                    "variable_2": "b",
                    "error": "computation failed",
                    "significant": False,
                }
            ],
            "spearman": [], "chi_square": [], "ttest": [], "anova": [],
        }
        items, _ = _build_statistical_items(stats_with_error)
        assert len(items) == 0

    def test_test_specific_fields_present(self):
        items, _ = _build_statistical_items(STATISTICS_FIXTURE)
        pearson_item = next(i for i in items if i["test"] == "pearson")
        assert "coefficient" in pearson_item
        assert pearson_item["coefficient"] == 0.75

        ttest_item = next(i for i in items if i["test"] == "ttest")
        assert "group_names" in ttest_item
        assert ttest_item["group_names"] == ["M", "F"]


# ===========================================================================
# TestBuildMlItems
# ===========================================================================

class TestBuildMlItems:
    def test_ml_items_created(self):
        ml_items, _, _, _ = _build_ml_items(ML_FIXTURE)
        assert len(ml_items) == 2  # skipped model excluded

    def test_best_model_has_high_priority(self):
        ml_items, _, _, _ = _build_ml_items(ML_FIXTURE)
        best = next(i for i in ml_items if i["is_best_model"])
        assert best["priority"] == PRIORITY_HIGH
        assert best["model_name"] == "RandomForestRegressor"

    def test_non_best_model_has_medium_priority(self):
        ml_items, _, _, _ = _build_ml_items(ML_FIXTURE)
        non_best = [i for i in ml_items if not i["is_best_model"]]
        assert len(non_best) == 1
        assert non_best[0]["priority"] == PRIORITY_MEDIUM

    def test_feature_items_created(self):
        _, feat_items, _, _ = _build_ml_items(ML_FIXTURE)
        assert len(feat_items) == 6  # 2 models × 3 features

    def test_top_3_features_high_priority(self):
        _, feat_items, _, _ = _build_ml_items(ML_FIXTURE)
        # For each model, first 3 features (j < 3) should be HIGH
        high_feats = [f for f in feat_items if f["priority"] == PRIORITY_HIGH]
        # j=0,1,2 → 3 high per model × 2 models = 6; but we only have 3 features per model
        # so all 3 features per model are high (j < 3 covers j=0,1,2)
        assert all(f["priority"] == PRIORITY_HIGH for f in feat_items)

    def test_feature_rank_assigned(self):
        _, feat_items, _, _ = _build_ml_items(ML_FIXTURE)
        model0_feats = [f for f in feat_items if f["model_name"] == "LinearRegression"]
        ranks = sorted(f["rank"] for f in model0_feats)
        assert ranks == [1, 2, 3]

    def test_skipped_models_excluded(self):
        ml_items, feat_items, _, _ = _build_ml_items(ML_FIXTURE)
        model_names = [i["model_name"] for i in ml_items]
        assert "SkippedModel" not in model_names


# ===========================================================================
# TestBuildEvidencePackage
# ===========================================================================

class TestBuildEvidencePackage:
    def test_package_has_required_keys(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        for key in ("analysis_id", "evidence_version", "datapilot_version", "metadata",
                    "dataset_summary", "data_quality", "eda_findings", "statistical_findings",
                    "ml_results", "feature_importance", "all_items", "warnings", "limitations", "validation"):
            assert key in pkg, f"Missing key: {key}"

    def test_all_sections_present(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert len(pkg["eda_findings"]) > 0
        assert len(pkg["statistical_findings"]) > 0
        assert len(pkg["ml_results"]) > 0
        assert len(pkg["feature_importance"]) > 0

    def test_analysis_id_propagated(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert pkg["analysis_id"] == session["analysis_id"]

    def test_warnings_collected(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert isinstance(pkg["warnings"], list)
        # ML fixture has a warning
        assert len(pkg["warnings"]) > 0

    def test_limitations_collected(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert isinstance(pkg["limitations"], list)
        assert len(pkg["limitations"]) > 0

    def test_validation_present(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert "valid" in pkg["validation"]
        assert "n_items" in pkg["validation"]

    def test_all_items_non_empty(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        assert len(pkg["all_items"]) > 0

    def test_empty_session_builds_package(self):
        session = create_analysis_session("empty")
        pkg = build_evidence_package(session)
        assert "analysis_id" in pkg
        assert pkg["all_items"] == []

    def test_partial_session_builds_package(self):
        session = create_analysis_session("partial")
        session["profile"] = PROFILE_FIXTURE
        # No eda/stats/ml
        pkg = build_evidence_package(session)
        assert len(pkg["all_items"]) == 6  # only dataset items
        assert pkg["eda_findings"] == []
        assert pkg["statistical_findings"] == []
        assert pkg["ml_results"] == []


# ===========================================================================
# TestValidation
# ===========================================================================

def _make_minimal_package(items: list[dict]) -> dict:
    """Build a minimal package structure for validation tests."""
    session = create_analysis_session("test")
    pkg = build_evidence_package(session)
    pkg["all_items"] = items
    return pkg


class TestValidation:
    def _item(self, **kwargs) -> dict:
        base = {
            "id": "stat_000",
            "category": CATEGORY_STATISTICAL,
            "priority": PRIORITY_MEDIUM,
            "source_module": "statistics",
        }
        base.update(kwargs)
        return base

    def test_valid_package_has_no_errors(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        result = validate_evidence_package(pkg)
        assert result["valid"] is True
        assert result["n_errors"] == 0

    def test_invalid_p_value_above_1(self):
        item = self._item(id="stat_001", p_value=1.5)
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("p_value" in e for e in result["errors"])

    def test_invalid_p_value_below_0(self):
        item = self._item(id="stat_001", p_value=-0.1)
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("p_value" in e for e in result["errors"])

    def test_invalid_correlation_above_1(self):
        item = self._item(id="stat_001", coefficient=1.5)
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("coefficient" in e for e in result["errors"])

    def test_invalid_correlation_below_neg1(self):
        item = self._item(id="stat_001", coefficient=-2.0)
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("coefficient" in e for e in result["errors"])

    def test_nan_p_value_flagged(self):
        item = self._item(id="stat_001", p_value=float("nan"))
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("p_value" in e for e in result["errors"])

    def test_inf_importance_flagged(self):
        item = self._item(id="feat_001", category=CATEGORY_FEATURE, importance=float("inf"))
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("importance" in e for e in result["errors"])

    def test_duplicate_ids_flagged(self):
        item1 = self._item(id="stat_001")
        item2 = self._item(id="stat_001")
        pkg = _make_minimal_package([item1, item2])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert any("Duplicate" in e for e in result["errors"])

    def test_missing_required_field_flagged(self):
        item = {"id": "stat_001", "category": CATEGORY_STATISTICAL}  # missing priority, source_module
        pkg = _make_minimal_package([item])
        result = validate_evidence_package(pkg)
        assert not result["valid"]
        assert len(result["errors"]) > 0

    def test_category_counts_correct(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        result = validate_evidence_package(pkg)
        cats = result["categories"]
        assert CATEGORY_DATASET in cats
        assert CATEGORY_STATISTICAL in cats
        assert CATEGORY_ML in cats
        assert CATEGORY_FEATURE in cats


# ===========================================================================
# TestJsonSerialization
# ===========================================================================

class TestJsonSerialization:
    def test_to_json_returns_string(self):
        session = create_analysis_session("test")
        pkg = build_evidence_package(session)
        result = to_json(pkg)
        assert isinstance(result, str)

    def test_to_json_is_valid_json(self):
        session = create_analysis_session("test")
        pkg = build_evidence_package(session)
        result = to_json(pkg)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)

    def test_full_package_round_trip(self):
        session = _make_full_session()
        pkg = build_evidence_package(session)
        serialized = to_json(pkg)
        parsed = json.loads(serialized)
        assert "analysis_id" in parsed
        assert "all_items" in parsed
        assert "metadata" in parsed

    def test_nan_values_not_in_json(self):
        session = create_analysis_session("test")
        pkg = build_evidence_package(session)
        # Inject a NaN
        pkg["all_items"].append({
            "id": "test_nan",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "test",
            "value": float("nan"),
        })
        serialized = to_json(pkg)
        assert "NaN" not in serialized
        # The value should be null
        parsed = json.loads(serialized)
        nan_item = next(i for i in parsed["all_items"] if i.get("id") == "test_nan")
        assert nan_item["value"] is None

    def test_numpy_types_serialized(self):
        session = create_analysis_session("test")
        pkg = build_evidence_package(session)
        pkg["all_items"].append({
            "id": "np_test_001",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "test",
            "int_val": np.int64(42),
            "float_val": np.float64(3.14),
            "bool_val": np.bool_(True),
        })
        serialized = to_json(pkg)
        parsed = json.loads(serialized)
        np_item = next(i for i in parsed["all_items"] if i.get("id") == "np_test_001")
        assert np_item["int_val"] == 42
        assert abs(np_item["float_val"] - 3.14) < 1e-6
        assert np_item["bool_val"] is True


# ===========================================================================
# TestGetLlmContext
# ===========================================================================

class TestGetLlmContext:
    def _pkg(self):
        return build_evidence_package(_make_full_session())

    def test_returns_required_keys(self):
        ctx = get_llm_context(self._pkg())
        for key in ("dataset", "metadata", "key_statistics", "eda_highlights",
                    "model_results", "feature_importance", "warnings", "limitations"):
            assert key in ctx, f"Missing key: {key}"

    def test_no_llm_calls_made(self):
        # Just ensure it completes without any external calls
        ctx = get_llm_context(self._pkg())
        assert ctx is not None

    def test_significant_stats_included(self):
        ctx = get_llm_context(self._pkg())
        # The pearson result is significant
        assert len(ctx["key_statistics"]) >= 1
        assert all(i.get("significant") for i in ctx["key_statistics"])

    def test_best_model_included(self):
        ctx = get_llm_context(self._pkg())
        assert len(ctx["model_results"]) == 1
        assert ctx["model_results"][0]["is_best_model"] is True

    def test_top_features_capped_at_10(self):
        ctx = get_llm_context(self._pkg())
        assert len(ctx["feature_importance"]) <= 10

    def test_warnings_included(self):
        ctx = get_llm_context(self._pkg())
        assert isinstance(ctx["warnings"], list)
        assert len(ctx["warnings"]) > 0


# ===========================================================================
# TestGetEvidenceForQuestion
# ===========================================================================

class TestGetEvidenceForQuestion:
    def _pkg(self):
        return build_evidence_package(_make_full_session())

    def test_feature_question_returns_feature_items(self):
        result = get_evidence_for_question(self._pkg(), "Which features are most important?")
        assert "evidence" in result
        cats = {i["category"] for i in result["evidence"]}
        assert CATEGORY_FEATURE in cats or CATEGORY_ML in cats

    def test_correlation_question_returns_statistical_items(self):
        result = get_evidence_for_question(self._pkg(), "Is there a correlation between variables?")
        assert "evidence" in result
        cats = {i["category"] for i in result["evidence"]}
        assert CATEGORY_STATISTICAL in cats or CATEGORY_EDA in cats

    def test_model_question_returns_ml_items(self):
        result = get_evidence_for_question(self._pkg(), "Which model performs best?")
        assert "evidence" in result
        cats = {i["category"] for i in result["evidence"]}
        assert CATEGORY_ML in cats or CATEGORY_FEATURE in cats

    def test_unknown_question_returns_llm_context(self):
        result = get_evidence_for_question(self._pkg(), "What is the weather like today?")
        # Falls back to LLM context keys
        assert "dataset" in result or "matched_categories" not in result

    def test_empty_question_returns_llm_context(self):
        result = get_evidence_for_question(self._pkg(), "")
        assert "dataset" in result or "metadata" in result

    def test_result_capped_at_20_items(self):
        result = get_evidence_for_question(self._pkg(), "correlation relationship association")
        if "evidence" in result:
            assert len(result["evidence"]) <= 20


# ===========================================================================
# TestFilterByPriority
# ===========================================================================

class TestFilterByPriority:
    def _pkg_with_items(self, items):
        session = create_analysis_session("test")
        pkg = build_evidence_package(session)
        pkg["all_items"] = items
        return pkg

    def _make_items(self):
        return [
            {"id": "h1", "category": CATEGORY_DATASET, "priority": PRIORITY_HIGH, "source_module": "s"},
            {"id": "m1", "category": CATEGORY_DATASET, "priority": PRIORITY_MEDIUM, "source_module": "s"},
            {"id": "l1", "category": CATEGORY_DATASET, "priority": PRIORITY_LOW, "source_module": "s"},
        ]

    def test_filter_high_returns_only_high(self):
        pkg = self._pkg_with_items(self._make_items())
        result = filter_by_priority(pkg, PRIORITY_HIGH)
        assert all(i["priority"] == PRIORITY_HIGH for i in result)
        assert len(result) == 1

    def test_filter_medium_returns_high_and_medium(self):
        pkg = self._pkg_with_items(self._make_items())
        result = filter_by_priority(pkg, PRIORITY_MEDIUM)
        priorities = {i["priority"] for i in result}
        assert PRIORITY_HIGH in priorities
        assert PRIORITY_MEDIUM in priorities
        assert PRIORITY_LOW not in priorities
        assert len(result) == 2

    def test_filter_low_returns_all(self):
        pkg = self._pkg_with_items(self._make_items())
        result = filter_by_priority(pkg, PRIORITY_LOW)
        assert len(result) == 3

    def test_empty_package_returns_empty(self):
        pkg = self._pkg_with_items([])
        result = filter_by_priority(pkg)
        assert result == []


# ===========================================================================
# TestAnalysisSessionFromState
# ===========================================================================

class TestAnalysisSessionFromState:
    def test_session_built_from_state_dict(self):
        state = {
            "filename": "my_data.csv",
            "profile": PROFILE_FIXTURE,
            "quality_results": QUALITY_FIXTURE,
            "eda_results": EDA_FIXTURE,
            "stats_results": STATISTICS_FIXTURE,
            "ml_results": ML_FIXTURE,
        }
        session = get_session_from_state(state)
        assert session["dataset_name"] == "my_data.csv"
        assert session["profile"] is PROFILE_FIXTURE
        assert session["quality"] is QUALITY_FIXTURE
        assert session["eda"] is EDA_FIXTURE
        assert session["statistics"] is STATISTICS_FIXTURE
        assert session["ml_experiment"] is ML_FIXTURE

    def test_missing_keys_handled_gracefully(self):
        state = {}
        session = get_session_from_state(state)
        assert session["dataset_name"] == "unknown"
        assert session["profile"] is None
        assert session["quality"] is None
        assert session["eda"] is None
        assert session["statistics"] is None
        assert session["ml_experiment"] is None
