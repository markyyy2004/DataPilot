"""
test_cleaner.py — Tests for modules/cleaner.py
"""
import pytest
import pandas as pd
import numpy as np

from modules.cleaner import detect_issues, clean_dataset


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def dirty_df():
    return pd.DataFrame({
        "age":    [25, 30, None, 30, 40],      # 1 missing, 1 duplicate row
        "income": [50000.0, 60000.0, 70000.0, 60000.0, 80000.0],
        "gender": ["M", "F", "M", "F", "M"],
        "const":  [1, 1, 1, 1, 1],             # constant column
    })


@pytest.fixture
def clean_df():
    return pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": ["x", "y", "z", "x", "y"],
    })


# ── detect_issues ─────────────────────────────────────────────────────────────

def test_detect_no_issues(clean_df):
    result = detect_issues(clean_df)
    assert result["duplicate_rows"] == 0
    assert result["missing"]["total_missing"] == 0
    assert result["constant_cols"] == []


def test_detect_duplicates(dirty_df):
    result = detect_issues(dirty_df)
    # Rows 1 and 3 are duplicates (age=30, income=60000, gender=F, const=1)
    assert result["duplicate_rows"] == 1
    assert result["duplicate_pct"] > 0


def test_detect_missing(dirty_df):
    result = detect_issues(dirty_df)
    assert result["missing"]["total_missing"] == 1
    assert result["missing"]["by_column"]["age"]["count"] == 1


def test_detect_constant_col(dirty_df):
    result = detect_issues(dirty_df)
    assert "const" in result["constant_cols"]


def test_detect_high_cardinality():
    df = pd.DataFrame({"id": [str(i) for i in range(100)], "val": range(100)})
    result = detect_issues(df)
    assert "id" in result["high_cardinality_cols"]


def test_detect_issues_severity_for_heavy_missing():
    df = pd.DataFrame({"a": [None] * 60 + [1] * 40})
    result = detect_issues(df)
    issues = [i for i in result["issues"] if i["column"] == "a"]
    # > 50% missing → error severity
    assert any(i["severity"] == "error" for i in issues)


def test_detect_empty_df():
    result = detect_issues(pd.DataFrame())
    assert any(i["type"] == "empty" for i in result["issues"])


# ── clean_dataset ─────────────────────────────────────────────────────────────

def test_clean_drop_duplicates(dirty_df):
    cleaned = clean_dataset(dirty_df, {"drop_duplicates": True})
    assert len(cleaned) == 4   # 5 rows - 1 duplicate


def test_clean_drop_rows_for_missing(dirty_df):
    strategy = {"missing": {"age": "drop_rows"}}
    cleaned = clean_dataset(dirty_df, strategy)
    assert cleaned["age"].isnull().sum() == 0
    assert len(cleaned) == 4   # 1 row dropped


def test_clean_mean_imputation():
    df = pd.DataFrame({"x": [1.0, None, 3.0]})
    cleaned = clean_dataset(df, {"missing": {"x": "mean"}})
    assert cleaned["x"].isnull().sum() == 0
    assert cleaned["x"].iloc[1] == pytest.approx(2.0)


def test_clean_median_imputation():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 5.0]})
    cleaned = clean_dataset(df, {"missing": {"x": "median"}})
    assert cleaned["x"].isnull().sum() == 0
    # Median of [1, 3, 5] = 3.0
    assert cleaned["x"].iloc[1] == pytest.approx(3.0)


def test_clean_mode_imputation():
    df = pd.DataFrame({"cat": ["a", None, "a", "b"]})
    cleaned = clean_dataset(df, {"missing": {"cat": "mode"}})
    assert cleaned["cat"].isnull().sum() == 0
    assert cleaned["cat"].iloc[1] == "a"


def test_clean_constant_fill():
    df = pd.DataFrame({"x": [1.0, None, 3.0]})
    cleaned = clean_dataset(df, {"missing": {"x": 99}})
    assert cleaned["x"].iloc[1] == 99


def test_clean_does_not_modify_original(dirty_df):
    original_len = len(dirty_df)
    clean_dataset(dirty_df, {"drop_duplicates": True})
    assert len(dirty_df) == original_len   # original untouched


def test_clean_unknown_column_ignored():
    df = pd.DataFrame({"a": [1, None, 3]})
    # Strategy references a column that doesn't exist — should not crash
    cleaned = clean_dataset(df, {"missing": {"nonexistent": "mean"}})
    assert list(cleaned.columns) == ["a"]


def test_clean_ffill():
    df = pd.DataFrame({"x": [1.0, None, None, 4.0]})
    cleaned = clean_dataset(df, {"missing": {"x": "ffill"}})
    assert cleaned["x"].tolist() == [1.0, 1.0, 1.0, 4.0]
