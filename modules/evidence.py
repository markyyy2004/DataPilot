"""
evidence.py — Evidence Layer: structured store of verified analytical results
Phase 6 — DataPilot v0.6.0
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Version constants
# ---------------------------------------------------------------------------
DATAPILOT_VERSION = "0.6.0"
EVIDENCE_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Priority constants
# ---------------------------------------------------------------------------
PRIORITY_HIGH = "high"
PRIORITY_MEDIUM = "medium"
PRIORITY_LOW = "low"

# ---------------------------------------------------------------------------
# Category constants
# ---------------------------------------------------------------------------
CATEGORY_DATASET = "dataset"
CATEGORY_QUALITY = "quality"
CATEGORY_EDA = "eda"
CATEGORY_STATISTICAL = "statistical"
CATEGORY_ML = "ml"
CATEGORY_FEATURE = "feature"

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
_PRIORITY_ORDER: dict[str, int] = {
    PRIORITY_HIGH: 0,
    PRIORITY_MEDIUM: 1,
    PRIORITY_LOW: 2,
}

# Keyword → categories map for question filtering
_KEYWORD_CATEGORIES: dict[str, list[str]] = {
    "feature": [CATEGORY_FEATURE, CATEGORY_ML],
    "important": [CATEGORY_FEATURE, CATEGORY_ML],
    "predict": [CATEGORY_ML, CATEGORY_FEATURE],
    "model": [CATEGORY_ML, CATEGORY_FEATURE],
    "accuracy": [CATEGORY_ML],
    "performance": [CATEGORY_ML],
    "f1": [CATEGORY_ML],
    "rmse": [CATEGORY_ML],
    "r2": [CATEGORY_ML],
    "mae": [CATEGORY_ML],
    "regression": [CATEGORY_ML, CATEGORY_FEATURE],
    "classification": [CATEGORY_ML, CATEGORY_FEATURE],
    "correlation": [CATEGORY_STATISTICAL, CATEGORY_EDA],
    "relationship": [CATEGORY_STATISTICAL, CATEGORY_EDA],
    "association": [CATEGORY_STATISTICAL, CATEGORY_EDA],
    "missing": [CATEGORY_QUALITY, CATEGORY_DATASET],
    "quality": [CATEGORY_QUALITY],
    "duplicate": [CATEGORY_QUALITY, CATEGORY_DATASET],
    "distribution": [CATEGORY_EDA],
    "outlier": [CATEGORY_EDA],
    "skew": [CATEGORY_EDA],
    "group": [CATEGORY_STATISTICAL],
    "difference": [CATEGORY_STATISTICAL],
    "significant": [CATEGORY_STATISTICAL],
    "dataset": [CATEGORY_DATASET],
    "rows": [CATEGORY_DATASET],
    "columns": [CATEGORY_DATASET],
    "size": [CATEGORY_DATASET],
    "target": [CATEGORY_ML, CATEGORY_FEATURE],
    "test": [CATEGORY_STATISTICAL],
    "p-value": [CATEGORY_STATISTICAL],
    "p_value": [CATEGORY_STATISTICAL],
}


# ---------------------------------------------------------------------------
# Private utility helpers
# ---------------------------------------------------------------------------

def _is_special_float(val: Any) -> bool:
    """Return True if val is a float NaN or Inf (includes numpy variants)."""
    try:
        f = float(val)
        return math.isnan(f) or math.isinf(f)
    except (TypeError, ValueError):
        return False


def _filter_category(items: list[dict], category: str) -> list[dict]:
    """Return items whose category matches."""
    return [i for i in items if i.get("category") == category]


# ---------------------------------------------------------------------------
# safe_serialize
# ---------------------------------------------------------------------------

def safe_serialize(obj: Any) -> Any:
    """Recursively convert numpy/pandas types to JSON-safe Python types."""
    # Import numpy lazily so tests can patch; also avoids hard dep at module level
    try:
        import numpy as np
        _has_numpy = True
    except ImportError:
        _has_numpy = False

    if _has_numpy:
        import numpy as np  # local re-import for isinstance checks
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            val = float(obj)
            return None if (math.isnan(val) or math.isinf(val)) else val
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return [safe_serialize(x) for x in obj.tolist()]

    # pandas types
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is pd.NaT:
        return None
    if isinstance(obj, pd.Series):
        return [safe_serialize(x) for x in obj.tolist()]

    # plain Python float
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj

    # dict
    if isinstance(obj, dict):
        return {k: safe_serialize(v) for k, v in obj.items()}

    # list / tuple
    if isinstance(obj, (list, tuple)):
        return [safe_serialize(x) for x in obj]

    return obj


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------

def to_json(package: dict, indent: int = 2) -> str:
    """Serialize an evidence package to a JSON string."""
    return json.dumps(safe_serialize(package), indent=indent, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# create_analysis_session
# ---------------------------------------------------------------------------

def create_analysis_session(dataset_name: str) -> dict:
    """Create a blank analysis session dict."""
    return {
        "analysis_id": str(uuid.uuid4())[:8],
        "dataset_name": dataset_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": None,
        "quality": None,
        "eda": None,
        "statistics": None,
        "ml_experiment": None,
    }


# ---------------------------------------------------------------------------
# Private item builders
# ---------------------------------------------------------------------------

def _build_metadata(session: dict, profile: dict | None, ml_experiment: dict | None) -> dict:
    shape = (profile or {}).get("shape", {})
    rows = shape.get("rows", 0)
    cols = shape.get("cols", 0)
    numerical_cols = (profile or {}).get("numerical_cols", [])
    categorical_cols = (profile or {}).get("categorical_cols", [])
    datetime_cols = (profile or {}).get("datetime_cols", [])

    target_col = None
    problem_type = None
    classification_type = None
    if ml_experiment:
        target_col = ml_experiment.get("target_col")
        problem_type = ml_experiment.get("problem_type")
        classification_type = ml_experiment.get("classification_type")

    return {
        "dataset_name": session.get("dataset_name", "unknown"),
        "analysis_id": session.get("analysis_id", ""),
        "created_at": session.get("created_at", ""),
        "datapilot_version": DATAPILOT_VERSION,
        "evidence_version": EVIDENCE_VERSION,
        "rows": rows,
        "cols": cols,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "target_col": target_col,
        "problem_type": problem_type,
        "classification_type": classification_type,
    }


def _build_dataset_summary(profile: dict | None) -> dict:
    if not profile:
        return {
            "rows": 0, "cols": 0, "memory_mb": 0.0, "duplicate_rows": 0,
            "missing_cells": 0, "missing_pct": 0.0,
            "numerical_cols": [], "categorical_cols": [], "datetime_cols": [],
        }
    shape = profile.get("shape", {})
    missing = profile.get("missing", {})
    return {
        "rows": shape.get("rows", 0),
        "cols": shape.get("cols", 0),
        "memory_mb": profile.get("memory_mb", 0.0),
        "duplicate_rows": profile.get("duplicate_rows", 0),
        "missing_cells": missing.get("missing_cells", 0),
        "missing_pct": missing.get("missing_pct", 0.0),
        "numerical_cols": profile.get("numerical_cols", []),
        "categorical_cols": profile.get("categorical_cols", []),
        "datetime_cols": profile.get("datetime_cols", []),
    }


def _build_data_quality_summary(quality: dict | None) -> dict:
    if not quality:
        return {
            "duplicate_rows": 0, "duplicate_pct": 0.0,
            "constant_cols": [], "high_cardinality_cols": [],
            "total_missing": 0, "total_missing_pct": 0.0,
            "issues": [],
        }
    missing = quality.get("missing", {})
    return {
        "duplicate_rows": quality.get("duplicate_rows", 0),
        "duplicate_pct": quality.get("duplicate_pct", 0.0),
        "constant_cols": quality.get("constant_cols", []),
        "high_cardinality_cols": quality.get("high_cardinality_cols", []),
        "total_missing": missing.get("total_missing", 0),
        "total_missing_pct": missing.get("total_pct", 0.0),
        "issues": quality.get("issues", []),
    }


def _build_dataset_items(profile: dict | None) -> list[dict]:
    if not profile:
        return []
    shape = profile.get("shape", {})
    missing = profile.get("missing", {})
    rows = shape.get("rows", 0)
    cols = shape.get("cols", 0)
    missing_cells = missing.get("missing_cells", 0)
    missing_pct = missing.get("missing_pct", 0.0)
    dup_rows = profile.get("duplicate_rows", 0)
    numerical_cols = profile.get("numerical_cols", [])
    categorical_cols = profile.get("categorical_cols", [])

    items = [
        {
            "id": "dataset_001",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "row_count",
            "value": rows,
            "interpretation": f"Dataset has {rows:,} rows.",
        },
        {
            "id": "dataset_002",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "column_count",
            "value": cols,
            "interpretation": f"Dataset has {cols} columns.",
        },
        {
            "id": "dataset_003",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_MEDIUM if missing_pct >= 5.0 else PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "missing_cells",
            "value": missing_cells,
            "interpretation": f"{missing_cells:,} missing cells ({missing_pct:.1f}% of all cells).",
        },
        {
            "id": "dataset_004",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_MEDIUM if dup_rows > 0 else PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "duplicate_rows",
            "value": dup_rows,
            "interpretation": f"{dup_rows:,} duplicate rows detected.",
        },
        {
            "id": "dataset_005",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "numerical_col_count",
            "value": len(numerical_cols),
            "interpretation": f"{len(numerical_cols)} numerical column(s): {', '.join(numerical_cols) if numerical_cols else 'none'}.",
        },
        {
            "id": "dataset_006",
            "category": CATEGORY_DATASET,
            "priority": PRIORITY_LOW,
            "source_module": "profiler",
            "metric": "categorical_col_count",
            "value": len(categorical_cols),
            "interpretation": f"{len(categorical_cols)} categorical column(s): {', '.join(categorical_cols) if categorical_cols else 'none'}.",
        },
    ]
    return items


def _build_quality_items(quality: dict | None) -> tuple[list[dict], list[str]]:
    if not quality:
        return [], []

    issues = quality.get("issues", [])
    items: list[dict] = []
    warnings: list[str] = []

    for i, issue in enumerate(issues):
        severity = issue.get("severity", "info")
        priority = PRIORITY_MEDIUM if severity in ("warning", "error") else PRIORITY_LOW
        item: dict = {
            "id": f"quality_{i:03d}",
            "category": CATEGORY_QUALITY,
            "priority": priority,
            "source_module": "cleaner",
            "issue_type": issue.get("type", "unknown"),
            "column": issue.get("column"),
            "message": issue.get("message", ""),
            "severity": severity,
        }
        items.append(item)
        if severity in ("warning", "error"):
            warnings.append(issue.get("message", ""))

    return items, warnings


def _build_eda_items(eda: dict | None) -> list[dict]:
    if not eda:
        return []

    items: list[dict] = []
    idx = 0

    # Correlation strong pairs from pearson and spearman
    correlation = eda.get("correlation", {})
    for method in ("pearson", "spearman"):
        method_data = correlation.get(method, {})
        strong_pairs = method_data.get("strong_pairs", [])
        for pair in strong_pairs:
            item: dict = {
                "id": f"eda_{idx:03d}",
                "category": CATEGORY_EDA,
                "priority": PRIORITY_MEDIUM,
                "source_module": "eda",
                "finding_type": "correlation",
                "method": method,
                "variable_1": pair.get("variable_1"),
                "variable_2": pair.get("variable_2"),
                "value": pair.get("value"),
                "interpretation": pair.get("interpretation", ""),
            }
            items.append(item)
            idx += 1

    # Insights
    insights = eda.get("insights", [])
    for insight in insights:
        severity = insight.get("severity", "info")
        priority = PRIORITY_MEDIUM if severity in ("strong", "warning") else PRIORITY_LOW
        item = {
            "id": f"eda_{idx:03d}",
            "category": CATEGORY_EDA,
            "priority": priority,
            "source_module": "eda",
            "finding_type": insight.get("type", "insight"),
            "column": insight.get("column"),
            "message": insight.get("message", ""),
            "severity": severity,
            "evidence": insight.get("evidence", {}),
        }
        items.append(item)
        idx += 1

    return items


def _build_statistical_items(statistics: dict | None) -> tuple[list[dict], list[str]]:
    if not statistics:
        return [], []

    items: list[dict] = []
    limitations_set: list[str] = []
    idx = 0

    test_types = ["pearson", "spearman", "chi_square", "ttest", "anova"]
    for test_type in test_types:
        results = statistics.get(test_type, [])
        if not isinstance(results, list):
            continue
        for result in results:
            if result.get("error") is not None:
                continue

            significant = result.get("significant", False)
            priority = PRIORITY_HIGH if significant else PRIORITY_MEDIUM

            item: dict = {
                "id": f"stat_{idx:03d}",
                "category": CATEGORY_STATISTICAL,
                "priority": priority,
                "source_module": "statistics",
                "test": result.get("test", test_type),
                "variable_1": result.get("variable_1"),
                "variable_2": result.get("variable_2"),
                "statistic": result.get("statistic"),
                "p_value": result.get("p_value"),
                "p_value_corrected": result.get("p_value_corrected"),
                "sample_size": result.get("sample_size"),
                "alpha": result.get("alpha"),
                "significant": significant,
                "significant_corrected": result.get("significant_corrected"),
                "interpretation": result.get("interpretation", ""),
                "warnings": result.get("warnings", []),
                "limitations": result.get("limitations", ""),
            }

            # Test-specific fields
            if test_type in ("pearson", "spearman"):
                item["coefficient"] = result.get("coefficient")
            elif test_type == "chi_square":
                item["degrees_of_freedom"] = result.get("degrees_of_freedom")
                item["expected_freq_ok"] = result.get("expected_freq_ok")
            elif test_type == "ttest":
                item["group_names"] = result.get("group_names")
                item["group_sizes"] = result.get("group_sizes")
                item["group_means"] = result.get("group_means")
            elif test_type == "anova":
                item["n_groups"] = result.get("n_groups")
                item["group_means"] = result.get("group_means")
                item["group_sizes"] = result.get("group_sizes")

            items.append(item)
            idx += 1

            # Collect unique limitations
            lim = result.get("limitations", "")
            if lim and lim not in limitations_set:
                limitations_set.append(lim)

    return items, limitations_set


def _build_ml_items(
    ml_experiment: dict | None,
) -> tuple[list[dict], list[dict], list[str], list[str]]:
    if not ml_experiment:
        return [], [], [], []

    ml_items: list[dict] = []
    feat_items: list[dict] = []
    warnings: list[str] = list(ml_experiment.get("warnings", []))
    limitations: list[str] = [
        "Model evaluated on a held-out test set. Performance may vary on new data.",
        "Feature importance values are relative within the model and should not be compared across models.",
    ]

    best_model_name = ml_experiment.get("best_model")
    target_col = ml_experiment.get("target_col")
    problem_type = ml_experiment.get("problem_type")
    split = ml_experiment.get("split", {})
    stratified = split.get("stratified", False)
    test_ratio = split.get("test_ratio", 0.2)

    model_results = ml_experiment.get("model_results", [])
    feat_global_idx = 0

    for i, model_result in enumerate(model_results):
        if model_result.get("skipped", False):
            continue
        if model_result.get("error") is not None:
            # Still include errored models? Spec says non-skipped. Keep them but mark.
            pass

        model_name = model_result.get("model_name", f"model_{i}")
        is_best = model_name == best_model_name
        priority = PRIORITY_HIGH if is_best else PRIORITY_MEDIUM

        ml_item: dict = {
            "id": f"ml_{i:03d}",
            "category": CATEGORY_ML,
            "priority": priority,
            "source_module": "ml_engine",
            "model_name": model_name,
            "target_col": target_col,
            "problem_type": problem_type,
            "is_best_model": is_best,
            "training_samples": model_result.get("training_samples"),
            "testing_samples": model_result.get("testing_samples"),
            "metrics": model_result.get("metrics", {}),
            "stratified": stratified,
            "test_ratio": test_ratio,
        }

        # Cross-validation
        cv = model_result.get("cross_validation")
        if cv and cv.get("error") is None:
            ml_item["cross_validation"] = {
                "mean": cv.get("mean"),
                "std": cv.get("std"),
                "n_folds": cv.get("n_folds"),
                "scoring": cv.get("scoring"),
            }

        ml_items.append(ml_item)

        # Feature importance items
        feature_importances = model_result.get("feature_importance", [])
        for j, fi in enumerate(feature_importances):
            feat_priority = PRIORITY_HIGH if j < 3 else PRIORITY_MEDIUM
            feat_item: dict = {
                "id": f"feat_{i:03d}_{j:02d}",
                "category": CATEGORY_FEATURE,
                "priority": feat_priority,
                "source_module": "ml_engine",
                "model_name": model_name,
                "target_col": target_col,
                "feature": fi.get("feature"),
                "importance": fi.get("importance"),
                "rank": j + 1,
                "is_best_model": is_best,
            }
            feat_items.append(feat_item)
            feat_global_idx += 1

    return ml_items, feat_items, warnings, limitations


# ---------------------------------------------------------------------------
# validate_evidence_package
# ---------------------------------------------------------------------------

def validate_evidence_package(package: dict) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    all_items = package.get("all_items", [])
    n_items = len(all_items)

    required_fields = {"id", "category", "priority", "source_module"}
    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {}

    for item in all_items:
        # Required fields
        for field in required_fields:
            if field not in item:
                errors.append(f"Item missing required field '{field}': {item.get('id', '<no id>')}")

        # Duplicate IDs
        item_id = item.get("id")
        if item_id:
            if item_id in seen_ids:
                errors.append(f"Duplicate item ID: {item_id}")
            seen_ids.add(item_id)

        # Category counts
        cat = item.get("category", "unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1

        # p_value validation
        pv = item.get("p_value")
        if pv is not None:
            if _is_special_float(pv):
                errors.append(f"Item {item_id}: p_value is NaN or Inf")
            else:
                try:
                    pv_f = float(pv)
                    if not (0.0 <= pv_f <= 1.0):
                        errors.append(f"Item {item_id}: p_value {pv_f} out of range [0, 1]")
                except (TypeError, ValueError):
                    pass

        # coefficient validation
        coef = item.get("coefficient")
        if coef is not None:
            if _is_special_float(coef):
                errors.append(f"Item {item_id}: coefficient is NaN or Inf")
            else:
                try:
                    coef_f = float(coef)
                    if not (-1.0 <= coef_f <= 1.0):
                        errors.append(f"Item {item_id}: coefficient {coef_f} out of range [-1, 1]")
                except (TypeError, ValueError):
                    pass

        # ML metric validations
        metrics = item.get("metrics", {})
        if metrics:
            for metric_name in ("accuracy", "f1", "precision", "recall"):
                val = metrics.get(metric_name)
                if val is not None:
                    if _is_special_float(val):
                        errors.append(f"Item {item_id}: metrics.{metric_name} is NaN or Inf")
                    else:
                        try:
                            val_f = float(val)
                            if not (0.0 <= val_f <= 1.0):
                                errors.append(
                                    f"Item {item_id}: metrics.{metric_name} {val_f} out of range [0, 1]"
                                )
                        except (TypeError, ValueError):
                            pass

        # importance validation
        importance = item.get("importance")
        if importance is not None:
            if _is_special_float(importance):
                errors.append(f"Item {item_id}: importance is NaN or Inf")
            else:
                try:
                    imp_f = float(importance)
                    if imp_f < 0.0:
                        errors.append(f"Item {item_id}: importance {imp_f} is negative")
                except (TypeError, ValueError):
                    pass

    # Try JSON serialization
    try:
        to_json(package)
    except Exception as exc:
        errors.append(f"JSON serialization failed: {exc}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "n_items": n_items,
        "n_errors": len(errors),
        "categories": category_counts,
    }


# ---------------------------------------------------------------------------
# build_evidence_package
# ---------------------------------------------------------------------------

def build_evidence_package(session: dict) -> dict:
    """Build the complete evidence package from an analysis session."""
    profile = session.get("profile")
    quality = session.get("quality")
    eda = session.get("eda")
    statistics = session.get("statistics")
    ml_experiment = session.get("ml_experiment")

    # Build sections
    metadata = _build_metadata(session, profile, ml_experiment)
    dataset_summary = _build_dataset_summary(profile)
    data_quality = _build_data_quality_summary(quality)

    dataset_items = _build_dataset_items(profile)
    quality_items, quality_warnings = _build_quality_items(quality)
    eda_items = _build_eda_items(eda)
    statistical_items, stat_limitations = _build_statistical_items(statistics)
    ml_items, feat_items, ml_warnings, ml_limitations = _build_ml_items(ml_experiment)

    # Aggregate all items
    all_items: list[dict] = (
        dataset_items + quality_items + eda_items + statistical_items + ml_items + feat_items
    )

    # Collect warnings and limitations (deduplicated, preserve order)
    all_warnings: list[str] = []
    seen_w: set[str] = set()
    for w in quality_warnings + ml_warnings:
        if w and w not in seen_w:
            all_warnings.append(w)
            seen_w.add(w)

    all_limitations: list[str] = []
    seen_l: set[str] = set()
    for lim in stat_limitations + ml_limitations:
        if lim and lim not in seen_l:
            all_limitations.append(lim)
            seen_l.add(lim)

    package: dict = {
        "analysis_id": session.get("analysis_id", ""),
        "evidence_version": EVIDENCE_VERSION,
        "datapilot_version": DATAPILOT_VERSION,
        "metadata": metadata,
        "dataset_summary": dataset_summary,
        "data_quality": data_quality,
        "eda_findings": _filter_category(all_items, CATEGORY_EDA),
        "statistical_findings": _filter_category(all_items, CATEGORY_STATISTICAL),
        "ml_results": _filter_category(all_items, CATEGORY_ML),
        "feature_importance": _filter_category(all_items, CATEGORY_FEATURE),
        "all_items": all_items,
        "warnings": all_warnings,
        "limitations": all_limitations,
        "validation": {},  # placeholder; filled below
    }

    # Safe-serialize the whole package
    package = safe_serialize(package)

    # Validate after serialization
    package["validation"] = validate_evidence_package(package)

    return package


# ---------------------------------------------------------------------------
# get_llm_context
# ---------------------------------------------------------------------------

def get_llm_context(package: dict) -> dict:
    """Return a compact subset of the evidence package for GenAI consumption."""
    all_items = package.get("all_items", [])

    # Significant stat items (up to 10)
    stat_items = _filter_category(all_items, CATEGORY_STATISTICAL)
    key_statistics = [i for i in stat_items if i.get("significant")][:10]

    # Medium+ priority EDA items (up to 10)
    eda_items = _filter_category(all_items, CATEGORY_EDA)
    eda_highlights = [
        i for i in eda_items
        if _PRIORITY_ORDER.get(i.get("priority", PRIORITY_LOW), 2) <= _PRIORITY_ORDER[PRIORITY_MEDIUM]
    ][:10]

    # Best model item
    ml_items = _filter_category(all_items, CATEGORY_ML)
    best_ml = [i for i in ml_items if i.get("is_best_model")]
    model_results = best_ml[:1]

    # Top 10 feature items from best model
    feat_items = _filter_category(all_items, CATEGORY_FEATURE)
    best_model_name = best_ml[0].get("model_name") if best_ml else None
    if best_model_name:
        feat_items = [f for f in feat_items if f.get("model_name") == best_model_name]
    top_features = feat_items[:10]

    return {
        "dataset": package.get("dataset_summary", {}),
        "metadata": package.get("metadata", {}),
        "key_statistics": key_statistics,
        "eda_highlights": eda_highlights,
        "model_results": model_results,
        "feature_importance": top_features,
        "warnings": package.get("warnings", []),
        "limitations": package.get("limitations", []),
    }


# ---------------------------------------------------------------------------
# get_evidence_for_question
# ---------------------------------------------------------------------------

def get_evidence_for_question(package: dict, question: str) -> dict:
    """Return evidence items relevant to a natural-language question."""
    all_items = package.get("all_items", [])
    question_lower = (question or "").lower()

    matched_categories: list[str] = []
    seen_cats: set[str] = set()

    for keyword, cats in _KEYWORD_CATEGORIES.items():
        if keyword in question_lower:
            for cat in cats:
                if cat not in seen_cats:
                    matched_categories.append(cat)
                    seen_cats.add(cat)

    if not matched_categories:
        return get_llm_context(package)

    # Filter and sort by priority
    filtered = [i for i in all_items if i.get("category") in seen_cats]
    filtered.sort(key=lambda x: _PRIORITY_ORDER.get(x.get("priority", PRIORITY_LOW), 2))
    evidence = filtered[:20]

    return {
        "question": question,
        "matched_categories": matched_categories,
        "evidence": evidence,
        "metadata": package.get("metadata", {}),
        "warnings": package.get("warnings", []),
        "limitations": package.get("limitations", []),
    }


# ---------------------------------------------------------------------------
# filter_by_priority
# ---------------------------------------------------------------------------

def filter_by_priority(package: dict, min_priority: str = PRIORITY_MEDIUM) -> list[dict]:
    """Return all_items where priority is >= min_priority threshold."""
    all_items = package.get("all_items", [])
    min_level = _PRIORITY_ORDER.get(min_priority, 1)
    return [
        item for item in all_items
        if _PRIORITY_ORDER.get(item.get("priority", PRIORITY_LOW), 2) <= min_level
    ]


# ---------------------------------------------------------------------------
# get_session_from_state
# ---------------------------------------------------------------------------

def get_session_from_state(state: dict) -> dict:
    """Build an analysis session from Streamlit session_state (passed as dict)."""
    session = create_analysis_session(state.get("filename", "unknown"))
    session["profile"] = state.get("profile")
    session["quality"] = state.get("quality_results")
    session["eda"] = state.get("eda_results")
    session["statistics"] = state.get("stats_results")
    session["ml_experiment"] = state.get("ml_results")
    return session
