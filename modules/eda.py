"""
eda.py — Exploratory Data Analysis Engine

All numerical results are computed from the data.  Nothing is invented.
Results are returned as structured dicts compatible with the Evidence Layer.

run_eda() output schema (top level)
------------------------------------
{
    "numerical":    { col: NumericalStats },
    "categorical":  { col: CategoricalStats },
    "correlation":  { "pearson": CorrelationResult, "spearman": CorrelationResult },
    "insights":     [ InsightDict, ... ]
}

NumericalStats:
    mean, median, std, min, max, q1, q3, iqr, skewness,
    outlier_count, outlier_pct, non_null_count

CategoricalStats:
    unique_count, value_counts {val: int}, pct_distribution {val: float},
    top_value, top_value_pct, is_high_cardinality

CorrelationResult:
    matrix  { col: { col: float } },
    strong_pairs  [ EvidenceCorrelation ]

EvidenceCorrelation  (Evidence Layer compatible):
    { "type": "correlation", "variable_1", "variable_2",
      "method", "value", "interpretation" }

InsightDict:
    { "type", "severity": "info"|"warning"|"strong", "message",
      "column": str|None, "evidence": dict }
"""

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

# ── Thresholds ────────────────────────────────────────────────────────────────
HIGH_CARDINALITY_THRESHOLD = 50     # unique cat values above this → high cardinality
CORRELATION_STRONG = 0.6            # |r| ≥ this → "strong"
CORRELATION_MODERATE = 0.4          # |r| ≥ this → "moderate"
SKEWNESS_HIGH = 1.0                 # |skew| ≥ this → highly skewed
SKEWNESS_MODERATE = 0.5
OUTLIER_FLAG_PCT = 5.0              # outlier % ≥ this → flag in insights
DOMINANT_VALUE_PCT = 80.0           # top value ≥ this % → flag in insights
MIN_ROWS_FOR_CORRELATION = 5        # need at least this many non-null pairs


# ── Public API ────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, profile: dict) -> dict:
    """
    Orchestrate the full EDA pipeline.

    Parameters
    ----------
    df      : the dataset
    profile : output of modules.profiler.profile_dataset()

    Returns
    -------
    dict  (see module docstring for schema)
    """
    numerical_cols: list[str] = profile.get("numerical_cols", [])
    categorical_cols: list[str] = profile.get("categorical_cols", [])

    num_results = numerical_summary(df, numerical_cols)
    cat_results = categorical_summary(df, categorical_cols)
    corr_results = compute_correlation(df, numerical_cols)
    insights = generate_insights(num_results, cat_results, corr_results)

    return {
        "numerical": num_results,
        "categorical": cat_results,
        "correlation": corr_results,
        "insights": insights,
    }


def numerical_summary(df: pd.DataFrame, numerical_cols: list[str]) -> dict:
    """
    Compute descriptive statistics for each numerical column.

    Skips constant columns and columns with fewer than 2 non-null values.
    """
    results: dict = {}
    for col in numerical_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 2:
            continue
        results[col] = _num_stats(series)
    return results


def categorical_summary(df: pd.DataFrame, categorical_cols: list[str]) -> dict:
    """
    Compute value distribution statistics for each categorical column.
    """
    results: dict = {}
    for col in categorical_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str)
        if series.empty:
            continue
        results[col] = _cat_stats(series)
    return results


def compute_correlation(
    df: pd.DataFrame,
    numerical_cols: list[str],
    methods: Optional[list[str]] = None,
) -> dict:
    """
    Compute Pearson and Spearman correlation matrices for numerical columns.

    Excludes constant columns and those without enough valid pairs.
    Returns matrices and evidence dicts for strong correlations.
    """
    if methods is None:
        methods = ["pearson", "spearman"]

    # Only keep columns with variance and enough non-null values
    usable = [
        col for col in numerical_cols
        if col in df.columns
        and pd.to_numeric(df[col], errors="coerce").nunique() > 1
        and pd.to_numeric(df[col], errors="coerce").count() >= MIN_ROWS_FOR_CORRELATION
    ]

    results: dict = {}
    if len(usable) < 2:
        for method in methods:
            results[method] = {"matrix": {}, "strong_pairs": []}
        return results

    numeric_df = df[usable].apply(pd.to_numeric, errors="coerce")

    for method in methods:
        matrix_df = numeric_df.corr(method=method)
        matrix = {
            col: {
                other: _safe_float(matrix_df.loc[col, other])
                for other in usable
            }
            for col in usable
        }
        strong_pairs = _find_strong_pairs(matrix, usable, method)
        results[method] = {"matrix": matrix, "strong_pairs": strong_pairs}

    return results


def analyze_relationship(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    col_kinds: dict,
) -> dict:
    """
    Compute relationship statistics between two columns.

    col_kinds maps column name → 'numerical' | 'categorical' | 'datetime'.

    Returns a dict with:
        plot_type   : "scatter" | "box" | "bar" | "unsupported"
        stats       : dict of relevant statistics
        evidence    : Evidence-Layer-compatible dict
    """
    x_kind = col_kinds.get(x_col, "categorical")
    y_kind = col_kinds.get(y_col, "categorical")

    if x_kind == "numerical" and y_kind == "numerical":
        return _relationship_num_num(df, x_col, y_col)
    elif x_kind == "categorical" and y_kind == "numerical":
        return _relationship_cat_num(df, x_col, y_col)
    elif x_kind == "numerical" and y_kind == "categorical":
        return _relationship_cat_num(df, y_col, x_col, flipped=True)
    else:
        return {"plot_type": "bar", "stats": {}, "evidence": {}}


def grouped_stats(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> dict:
    """
    Compute per-group descriptive statistics.

    Returns
    -------
    {
        "group_col":  str,
        "value_col":  str,
        "groups": [
            {"group": val, "count": int, "mean": float, "median": float, "std": float}
        ],
        "overall_mean": float,
        "overall_std":  float
    }
    """
    if group_col not in df.columns or value_col not in df.columns:
        return {}

    numeric = pd.to_numeric(df[value_col], errors="coerce")
    temp = pd.DataFrame({"group": df[group_col].astype(str), "value": numeric})
    temp = temp.dropna()

    if temp.empty:
        return {}

    groups = []
    for grp, sub in temp.groupby("group", sort=True):
        groups.append({
            "group": str(grp),
            "count": int(len(sub)),
            "mean": _safe_float(sub["value"].mean()),
            "median": _safe_float(sub["value"].median()),
            "std": _safe_float(sub["value"].std()),
        })

    return {
        "group_col": group_col,
        "value_col": value_col,
        "groups": groups,
        "overall_mean": _safe_float(temp["value"].mean()),
        "overall_std": _safe_float(temp["value"].std()),
    }


def generate_insights(
    numerical_results: dict,
    categorical_results: dict,
    correlation_results: dict,
) -> list[dict]:
    """
    Derive a list of structured, evidence-backed observations.

    Uses careful language: associations, not causation.
    """
    insights: list[dict] = []

    # ── Strong correlations ───────────────────────────────────────────────
    for method in ("pearson", "spearman"):
        pairs = correlation_results.get(method, {}).get("strong_pairs", [])
        for pair in pairs:
            if abs(pair["value"]) >= CORRELATION_STRONG:
                insights.append({
                    "type": "strong_correlation",
                    "severity": "strong",
                    "column": None,
                    "message": (
                        f"{pair['variable_1']} and {pair['variable_2']} show a "
                        f"{pair['interpretation'].lower()} "
                        f"({method.capitalize()} r = {pair['value']:.2f})."
                    ),
                    "evidence": pair,
                })

    # ── Skewed columns ────────────────────────────────────────────────────
    for col, stats_dict in numerical_results.items():
        skew = stats_dict.get("skewness")
        if skew is None:
            continue
        if abs(skew) >= SKEWNESS_HIGH:
            direction = "right" if skew > 0 else "left"
            insights.append({
                "type": "high_skewness",
                "severity": "warning",
                "column": col,
                "message": (
                    f"'{col}' is highly {direction}-skewed (skewness = {skew:.2f}). "
                    "The distribution has a long tail; median may be more representative than mean."
                ),
                "evidence": {"column": col, "skewness": skew},
            })

    # ── Outlier-heavy columns ─────────────────────────────────────────────
    for col, stats_dict in numerical_results.items():
        out_pct = stats_dict.get("outlier_pct", 0.0)
        out_count = stats_dict.get("outlier_count", 0)
        if out_count is None or out_pct is None:
            continue
        if out_pct >= OUTLIER_FLAG_PCT:
            insights.append({
                "type": "potential_outliers",
                "severity": "warning",
                "column": col,
                "message": (
                    f"'{col}' has {out_count:,} potential outlier(s) "
                    f"({out_pct:.1f}% of non-null values) based on the IQR method."
                ),
                "evidence": {"column": col, "outlier_count": out_count,
                             "outlier_pct": out_pct},
            })

    # ── Dominant categorical values ───────────────────────────────────────
    for col, stats_dict in categorical_results.items():
        top_pct = stats_dict.get("top_value_pct", 0.0)
        top_val = stats_dict.get("top_value", "")
        if top_pct is None:
            continue
        if top_pct >= DOMINANT_VALUE_PCT:
            insights.append({
                "type": "dominant_category",
                "severity": "info",
                "column": col,
                "message": (
                    f"In '{col}', the value '{top_val}' accounts for {top_pct:.1f}% of entries. "
                    "This high imbalance may affect analyses that use this column."
                ),
                "evidence": {"column": col, "top_value": top_val,
                             "top_value_pct": top_pct},
            })

    # ── High-cardinality categorical ──────────────────────────────────────
    for col, stats_dict in categorical_results.items():
        if stats_dict.get("is_high_cardinality", False):
            insights.append({
                "type": "high_cardinality",
                "severity": "info",
                "column": col,
                "message": (
                    f"'{col}' has {stats_dict['unique_count']:,} unique values. "
                    "Consider grouping or encoding before using in ML models."
                ),
                "evidence": {"column": col,
                             "unique_count": stats_dict["unique_count"]},
            })

    # De-duplicate insights of the same type/column
    seen: set = set()
    deduplicated: list[dict] = []
    for item in insights:
        key = (item["type"], item.get("column"))
        if key not in seen:
            seen.add(key)
            deduplicated.append(item)

    return deduplicated


# ── Private helpers ────────────────────────────────────────────────────────────

def _num_stats(series: pd.Series) -> dict:
    """Compute full numerical statistics for a clean (no-NaN) numeric Series."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outliers = series[(series < lower_fence) | (series > upper_fence)]
    outlier_count = int(len(outliers))
    non_null = int(len(series))
    outlier_pct = round(outlier_count / non_null * 100, 2) if non_null else 0.0

    try:
        skewness = _safe_float(float(stats.skew(series.values)))
    except Exception:
        skewness = None

    return {
        "mean":          _safe_float(series.mean()),
        "median":        _safe_float(series.median()),
        "std":           _safe_float(series.std()),
        "min":           _safe_float(series.min()),
        "max":           _safe_float(series.max()),
        "q1":            _safe_float(q1),
        "q3":            _safe_float(q3),
        "iqr":           _safe_float(iqr),
        "skewness":      skewness,
        "outlier_count": outlier_count,
        "outlier_pct":   outlier_pct,
        "non_null_count": non_null,
    }


def _cat_stats(series: pd.Series) -> dict:
    """Compute distribution statistics for a string-valued Series (no NaN)."""
    vc = series.value_counts()
    total = int(len(series))
    unique_count = int(len(vc))          # number of distinct category labels
    is_high = unique_count > HIGH_CARDINALITY_THRESHOLD

    value_counts = {str(k): int(v) for k, v in vc.items()}
    pct_dist = {str(k): round(int(v) / total * 100, 2)
                for k, v in vc.items()}

    top_value = str(vc.index[0]) if not vc.empty else ""
    top_value_pct = round(int(vc.iloc[0]) / total * 100, 2) if not vc.empty else 0.0

    return {
        "unique_count":       unique_count,
        "value_counts":       value_counts,
        "pct_distribution":   pct_dist,
        "top_value":          top_value,
        "top_value_pct":      top_value_pct,
        "is_high_cardinality": is_high,
    }


def _find_strong_pairs(matrix: dict, cols: list[str], method: str) -> list[dict]:
    """Return Evidence-Layer dicts for pairs with |r| >= CORRELATION_MODERATE."""
    pairs: list[dict] = []
    seen: set = set()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1:]:
            val = matrix.get(col_a, {}).get(col_b)
            if val is None:
                continue
            if abs(val) < CORRELATION_MODERATE:
                continue
            key = tuple(sorted([col_a, col_b]))
            if key in seen:
                continue
            seen.add(key)
            pairs.append({
                "type": "correlation",
                "variable_1": col_a,
                "variable_2": col_b,
                "method": method,
                "value": round(val, 4),
                "interpretation": _interpret_correlation(val),
            })
    # Sort by absolute value descending
    pairs.sort(key=lambda p: abs(p["value"]), reverse=True)
    return pairs


def _interpret_correlation(r: float) -> str:
    abs_r = abs(r)
    direction = "positive" if r > 0 else "negative"
    if abs_r >= 0.9:
        strength = "Very strong"
    elif abs_r >= 0.7:
        strength = "Strong"
    elif abs_r >= CORRELATION_STRONG:
        strength = "Moderate-strong"
    elif abs_r >= CORRELATION_MODERATE:
        strength = "Moderate"
    else:
        strength = "Weak"
    return f"{strength} {direction} association"


def _relationship_num_num(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    paired = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(paired) < 3:
        return {"plot_type": "scatter", "stats": {}, "evidence": {}}
    r, p_val = stats.pearsonr(paired[x_col], paired[y_col])
    return {
        "plot_type": "scatter",
        "stats": {
            "pearson_r": _safe_float(r),
            "p_value":   _safe_float(p_val),
            "n":         int(len(paired)),
        },
        "evidence": {
            "type": "correlation",
            "variable_1": x_col,
            "variable_2": y_col,
            "method": "pearson",
            "value": round(float(r), 4),
            "interpretation": _interpret_correlation(float(r)),
        },
    }


def _relationship_cat_num(
    df: pd.DataFrame, cat_col: str, num_col: str, flipped: bool = False
) -> dict:
    numeric = pd.to_numeric(df[num_col], errors="coerce")
    temp = pd.DataFrame({"cat": df[cat_col].astype(str), "val": numeric}).dropna()
    if temp.empty:
        return {"plot_type": "box", "stats": {}, "evidence": {}}

    group_means = temp.groupby("cat")["val"].mean().to_dict()
    return {
        "plot_type": "box",
        "flipped": flipped,
        "stats": {
            "group_means": {str(k): _safe_float(v) for k, v in group_means.items()},
            "n": int(len(temp)),
        },
        "evidence": {
            "type": "group_comparison",
            "categorical_col": cat_col,
            "numerical_col": num_col,
            "group_means": {str(k): _safe_float(v) for k, v in group_means.items()},
        },
    }


def _safe_float(value) -> float | None:
    """Convert to Python float; return None for NaN/inf."""
    try:
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None
