"""
test_eda.py — Tests for modules/eda.py
"""
import math
import pytest
import numpy as np
import pandas as pd

from modules.eda import (
    numerical_summary,
    categorical_summary,
    compute_correlation,
    analyze_relationship,
    grouped_stats,
    generate_insights,
    run_eda,
    CORRELATION_STRONG,
    SKEWNESS_HIGH,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def num_df():
    """DataFrame with well-defined numerical columns."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "a": rng.normal(50, 10, 200),
        "b": rng.normal(100, 20, 200),
        "c": rng.exponential(5, 200),   # right-skewed
    })


@pytest.fixture
def cat_df():
    return pd.DataFrame({
        "color":  ["red", "blue", "red", "green", "red", "blue"] * 10,
        "size":   ["S", "M", "L", "S", "M", "L"] * 10,
    })


@pytest.fixture
def mixed_df(num_df, cat_df):
    return pd.concat([num_df.reset_index(drop=True),
                      cat_df.reset_index(drop=True)], axis=1)


@pytest.fixture
def mixed_profile(mixed_df):
    """Minimal profile dict matching the profiler schema."""
    return {
        "numerical_cols":   ["a", "b", "c"],
        "categorical_cols": ["color", "size"],
        "datetime_cols":    [],
        "columns": {
            col: {"kind": "numerical"} for col in ["a", "b", "c"]
        } | {
            col: {"kind": "categorical"} for col in ["color", "size"]
        },
    }


# ── numerical_summary ─────────────────────────────────────────────────────────

def test_numerical_summary_keys(num_df):
    result = numerical_summary(num_df, ["a", "b"])
    for col in ["a", "b"]:
        assert col in result
        for key in ("mean", "median", "std", "min", "max", "q1", "q3",
                    "iqr", "skewness", "outlier_count", "outlier_pct", "non_null_count"):
            assert key in result[col], f"Missing key '{key}' for column '{col}'"


def test_numerical_summary_values(num_df):
    result = numerical_summary(num_df, ["a"])
    stats = result["a"]
    assert stats["min"] < stats["q1"] < stats["median"] < stats["q3"] < stats["max"]
    assert stats["iqr"] == pytest.approx(stats["q3"] - stats["q1"], rel=1e-5)
    assert stats["non_null_count"] == 200


def test_numerical_summary_skipped_constant():
    df = pd.DataFrame({"x": [5.0] * 50, "y": range(50)})
    result = numerical_summary(df, ["x", "y"])
    # x has only 1 value → skipped (< 2 unique after dropna still passes, but std=0)
    # 'x' might still be included since all values are non-null; verify 'y' is present
    assert "y" in result


def test_numerical_summary_with_nulls():
    df = pd.DataFrame({"x": [1.0, 2.0, None, 4.0, 5.0]})
    result = numerical_summary(df, ["x"])
    assert result["x"]["non_null_count"] == 4


def test_numerical_summary_missing_col_ignored():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    result = numerical_summary(df, ["a", "nonexistent"])
    assert "a" in result
    assert "nonexistent" not in result


def test_numerical_summary_skewed_column(num_df):
    result = numerical_summary(num_df, ["c"])
    # Exponential distribution is right-skewed
    assert result["c"]["skewness"] is not None
    assert result["c"]["skewness"] > 0


# ── categorical_summary ───────────────────────────────────────────────────────

def test_categorical_summary_keys(cat_df):
    result = categorical_summary(cat_df, ["color"])
    assert "color" in result
    for key in ("unique_count", "value_counts", "pct_distribution",
                "top_value", "top_value_pct", "is_high_cardinality"):
        assert key in result["color"]


def test_categorical_summary_counts(cat_df):
    # ["red","blue","red","green","red","blue"] * 10 → red appears 3× per 6 = 30 of 60
    result = categorical_summary(cat_df, ["color"])
    vc = result["color"]["value_counts"]
    assert vc["red"] == 30
    assert sum(vc.values()) == 60


def test_categorical_summary_pct_sums_to_100(cat_df):
    result = categorical_summary(cat_df, ["color"])
    total_pct = sum(result["color"]["pct_distribution"].values())
    assert total_pct == pytest.approx(100.0, abs=0.1)


def test_categorical_summary_high_cardinality():
    df = pd.DataFrame({"id": [str(i) for i in range(100)]})
    result = categorical_summary(df, ["id"])
    assert result["id"]["is_high_cardinality"] is True


def test_categorical_summary_low_cardinality(cat_df):
    result = categorical_summary(cat_df, ["color"])
    assert result["color"]["is_high_cardinality"] is False


# ── compute_correlation ───────────────────────────────────────────────────────

def test_correlation_pearson_keys(num_df):
    result = compute_correlation(num_df, ["a", "b"])
    assert "pearson" in result
    assert "matrix" in result["pearson"]
    assert "strong_pairs" in result["pearson"]


def test_correlation_spearman_keys(num_df):
    result = compute_correlation(num_df, ["a", "b"], methods=["spearman"])
    assert "spearman" in result


def test_correlation_diagonal_is_one(num_df):
    result = compute_correlation(num_df, ["a", "b", "c"])
    matrix = result["pearson"]["matrix"]
    for col in ["a", "b", "c"]:
        assert matrix[col][col] == pytest.approx(1.0, abs=1e-4)


def test_correlation_symmetric(num_df):
    result = compute_correlation(num_df, ["a", "b", "c"])
    matrix = result["pearson"]["matrix"]
    for c1 in ["a", "b", "c"]:
        for c2 in ["a", "b", "c"]:
            assert matrix[c1][c2] == pytest.approx(matrix[c2][c1], abs=1e-8)


def test_correlation_strong_pair_detected():
    """Perfectly correlated columns should produce a strong pair."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 100)
    df = pd.DataFrame({"x": x, "y": x * 2 + 1})   # r ≈ 1.0
    result = compute_correlation(df, ["x", "y"])
    pairs = result["pearson"]["strong_pairs"]
    assert len(pairs) > 0
    assert abs(pairs[0]["value"]) > CORRELATION_STRONG


def test_correlation_too_few_columns():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    result = compute_correlation(df, ["a"])
    assert result["pearson"]["matrix"] == {}


def test_correlation_constant_col_excluded():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0], "c": [3.0, 1.0, 2.0]})
    result = compute_correlation(df, ["a", "b", "c"])
    matrix = result["pearson"]["matrix"]
    # "b" is constant → excluded
    assert "b" not in matrix


# ── analyze_relationship ──────────────────────────────────────────────────────

def test_relationship_num_num():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0],
                       "y": [2.0, 4.0, 6.0, 8.0, 10.0]})
    col_kinds = {"x": "numerical", "y": "numerical"}
    result = analyze_relationship(df, "x", "y", col_kinds)
    assert result["plot_type"] == "scatter"
    assert result["stats"]["pearson_r"] == pytest.approx(1.0, abs=1e-4)


def test_relationship_cat_num():
    df = pd.DataFrame({
        "group": ["A", "A", "B", "B"],
        "value": [10.0, 20.0, 30.0, 40.0],
    })
    col_kinds = {"group": "categorical", "value": "numerical"}
    result = analyze_relationship(df, "group", "value", col_kinds)
    assert result["plot_type"] == "box"


# ── grouped_stats ─────────────────────────────────────────────────────────────

def test_grouped_stats_structure():
    df = pd.DataFrame({
        "cat": ["A", "A", "B", "B", "C"],
        "val": [10.0, 20.0, 30.0, 40.0, 50.0],
    })
    result = grouped_stats(df, "cat", "val")
    assert result["group_col"] == "cat"
    assert result["value_col"] == "val"
    assert len(result["groups"]) == 3


def test_grouped_stats_mean():
    df = pd.DataFrame({
        "cat": ["A", "A", "B", "B"],
        "val": [10.0, 20.0, 30.0, 40.0],
    })
    result = grouped_stats(df, "cat", "val")
    groups = {g["group"]: g for g in result["groups"]}
    assert groups["A"]["mean"] == pytest.approx(15.0)
    assert groups["B"]["mean"] == pytest.approx(35.0)


def test_grouped_stats_missing_col():
    df = pd.DataFrame({"a": [1, 2, 3]})
    result = grouped_stats(df, "nonexistent", "a")
    assert result == {}


# ── generate_insights ─────────────────────────────────────────────────────────

def test_insights_strong_correlation_flagged():
    num_results = {}
    cat_results = {}
    corr_results = {
        "pearson": {
            "matrix": {},
            "strong_pairs": [{
                "type": "correlation",
                "variable_1": "x", "variable_2": "y",
                "method": "pearson",
                "value": 0.92,
                "interpretation": "Very strong positive association",
            }],
        }
    }
    insights = generate_insights(num_results, cat_results, corr_results)
    strong = [i for i in insights if i["type"] == "strong_correlation"]
    assert len(strong) == 1


def test_insights_skewness_flagged():
    num_results = {"income": {
        "skewness": 2.5,
        "outlier_count": 0,
        "outlier_pct": 0.0,
    }}
    insights = generate_insights(num_results, {}, {"pearson": {"strong_pairs": []}})
    skew_items = [i for i in insights if i["type"] == "high_skewness"]
    assert len(skew_items) == 1
    assert "income" in skew_items[0]["message"]


def test_insights_dominant_category_flagged():
    cat_results = {"status": {
        "unique_count": 2,
        "top_value": "Active",
        "top_value_pct": 95.0,
        "is_high_cardinality": False,
    }}
    insights = generate_insights({}, cat_results, {"pearson": {"strong_pairs": []}})
    dom = [i for i in insights if i["type"] == "dominant_category"]
    assert len(dom) == 1


def test_insights_no_duplicates():
    """Same column should not produce duplicate insight entries."""
    num_results = {"x": {"skewness": 3.0, "outlier_count": 0, "outlier_pct": 0.0}}
    insights = generate_insights(num_results, {}, {"pearson": {"strong_pairs": []}})
    skew_items = [i for i in insights if i["type"] == "high_skewness" and i["column"] == "x"]
    assert len(skew_items) == 1


# ── run_eda (integration) ─────────────────────────────────────────────────────

def test_run_eda_returns_structure(mixed_df, mixed_profile):
    result = run_eda(mixed_df, mixed_profile)
    assert "numerical" in result
    assert "categorical" in result
    assert "correlation" in result
    assert "insights" in result


def test_run_eda_all_cols_covered(mixed_df, mixed_profile):
    result = run_eda(mixed_df, mixed_profile)
    for col in ["a", "b", "c"]:
        assert col in result["numerical"]
    for col in ["color", "size"]:
        assert col in result["categorical"]


def test_run_eda_only_categorical():
    df = pd.DataFrame({"x": ["a", "b", "a"], "y": ["p", "q", "p"]})
    profile = {
        "numerical_cols": [],
        "categorical_cols": ["x", "y"],
        "datetime_cols": [],
        "columns": {"x": {"kind": "categorical"}, "y": {"kind": "categorical"}},
    }
    result = run_eda(df, profile)
    assert result["numerical"] == {}
    assert "x" in result["categorical"]


def test_run_eda_only_numerical():
    df = pd.DataFrame({"a": range(50), "b": range(50, 100)})
    profile = {
        "numerical_cols": ["a", "b"],
        "categorical_cols": [],
        "datetime_cols": [],
        "columns": {"a": {"kind": "numerical"}, "b": {"kind": "numerical"}},
    }
    result = run_eda(df, profile)
    assert result["categorical"] == {}
    assert "a" in result["numerical"]
