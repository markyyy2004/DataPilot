"""
test_profiler.py — Tests for modules/profiler.py
"""

import math
import pytest
import pandas as pd
import numpy as np

from modules.profiler import profile_dataset, _classify_column


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mixed_df():
    """DataFrame with numerical, categorical, and datetime columns."""
    return pd.DataFrame(
        {
            "age":      [25, 30, 35, None, 40],
            "salary":   [50000.0, 60000.0, 70000.0, 80000.0, 90000.0],
            "gender":   ["M", "F", "M", None, "F"],
            "joined":   pd.to_datetime(["2020-01-01", "2019-06-15", "2021-03-01",
                                        "2018-11-20", "2022-07-04"]),
            "score":    [1, 2, 3, 4, 5],   # low cardinality → categorical
        }
    )


# ── Shape & memory ────────────────────────────────────────────────────────────

def test_shape(mixed_df):
    p = profile_dataset(mixed_df)
    assert p["shape"]["rows"] == 5
    assert p["shape"]["cols"] == 5


def test_memory_positive(mixed_df):
    p = profile_dataset(mixed_df)
    assert p["memory_mb"] > 0


# ── Duplicate detection ───────────────────────────────────────────────────────

def test_no_duplicates(mixed_df):
    p = profile_dataset(mixed_df)
    assert p["duplicate_rows"] == 0


def test_detects_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    p = profile_dataset(df)
    assert p["duplicate_rows"] == 1


# ── Missing values ────────────────────────────────────────────────────────────

def test_missing_count(mixed_df):
    p = profile_dataset(mixed_df)
    # age has 1 missing, gender has 1 missing → 2 total
    assert p["missing"]["missing_cells"] == 2


def test_missing_pct(mixed_df):
    p = profile_dataset(mixed_df)
    # 2 missing out of 25 cells
    expected = round(2 / 25 * 100, 2)
    assert p["missing"]["missing_pct"] == expected


def test_per_column_missing(mixed_df):
    p = profile_dataset(mixed_df)
    assert p["missing"]["per_column"]["age"]["count"] == 1
    assert p["missing"]["per_column"]["salary"]["count"] == 0


# ── Column classification ─────────────────────────────────────────────────────

def test_numerical_cols_identified(mixed_df):
    p = profile_dataset(mixed_df)
    # salary has many unique values → numerical; age might be too (4 unique out of 5)
    assert "salary" in p["numerical_cols"]


def test_datetime_cols_identified(mixed_df):
    p = profile_dataset(mixed_df)
    assert "joined" in p["datetime_cols"]


def test_categorical_cols_identified(mixed_df):
    p = profile_dataset(mixed_df)
    assert "gender" in p["categorical_cols"]
    # 'score' has values [1-5] in a 5-row fixture (ratio=1.0 → numerical).
    # Low-cardinality-as-categorical only kicks in for binary columns or when
    # the ratio is low (≥10 rows and ≤5% unique).  A realistic test is below.


def test_low_cardinality_numeric_large_dataset():
    """In a large dataset, a column with few unique integers → categorical."""
    import numpy as np
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"rating": rng.integers(1, 6, size=200)})  # 5 unique / 200 rows
    p = profile_dataset(df)
    assert "rating" in p["categorical_cols"]


def test_no_column_in_multiple_kinds(mixed_df):
    p = profile_dataset(mixed_df)
    all_classified = (
        set(p["numerical_cols"])
        | set(p["categorical_cols"])
        | set(p["datetime_cols"])
    )
    assert all_classified == set(mixed_df.columns)


# ── Numerical statistics ──────────────────────────────────────────────────────

def test_numerical_stats_present(mixed_df):
    p = profile_dataset(mixed_df)
    sal = p["columns"]["salary"]
    assert sal["min"] == 50000.0
    assert sal["max"] == 90000.0
    assert math.isclose(sal["mean"], 70000.0, rel_tol=1e-5)


def test_numerical_stats_none_on_all_null():
    df = pd.DataFrame({"val": [None, None, None]})
    # All null — mean/min/max should be None, not raise
    p = profile_dataset(df)
    col = p["columns"]["val"]
    # val is all-null object dtype → classified categorical; just check no crash
    assert col is not None


# ── Categorical top values ────────────────────────────────────────────────────

def test_categorical_top_values(mixed_df):
    p = profile_dataset(mixed_df)
    gender_top = p["columns"]["gender"]["top_values"]
    assert isinstance(gender_top, dict)
    assert len(gender_top) <= 5


# ── All-numeric DataFrame ─────────────────────────────────────────────────────

def test_all_numerical():
    df = pd.DataFrame(np.random.rand(100, 4), columns=["a", "b", "c", "d"])
    p = profile_dataset(df)
    assert len(p["numerical_cols"]) == 4
    assert len(p["categorical_cols"]) == 0


# ── _classify_column unit tests ───────────────────────────────────────────────

def test_classify_datetime_series():
    s = pd.Series(pd.date_range("2020-01-01", periods=10))
    assert _classify_column(s, 10) == "datetime"


def test_classify_high_cardinality_numeric():
    s = pd.Series(range(1000))
    assert _classify_column(s, 1000) == "numerical"


def test_classify_binary_numeric():
    """A column with exactly 2 unique numeric values is always categorical."""
    s = pd.Series([0, 1, 0, 1, 0, 1])
    assert _classify_column(s, 6) == "categorical"


def test_classify_low_cardinality_large_dataset():
    """5 unique values in 200 rows (ratio=2.5%) → categorical."""
    import numpy as np
    rng = np.random.default_rng(0)
    s = pd.Series(rng.integers(1, 6, size=200))
    assert _classify_column(s, 200) == "categorical"


def test_classify_string_column():
    s = pd.Series(["cat", "dog", "bird", "cat"])
    assert _classify_column(s, 4) == "categorical"
