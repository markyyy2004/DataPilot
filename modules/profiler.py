"""
profiler.py — Automatic dataset profiling

Analyses a DataFrame and returns a structured dict of verified facts about
the dataset.  No values are invented — every number comes from Pandas/NumPy.

Profile schema
--------------
{
    "shape":            {"rows": int, "cols": int},
    "memory_mb":        float,
    "duplicate_rows":   int,
    "missing": {
        "total_cells":  int,
        "missing_cells":int,
        "missing_pct":  float,
        "per_column": {
            col: {"count": int, "pct": float}
        }
    },
    "numerical_cols":   [str, ...],
    "categorical_cols": [str, ...],
    "datetime_cols":    [str, ...],
    "columns": {
        col: {
            "dtype":         str,
            "kind":          "numerical" | "categorical" | "datetime",
            "missing_count": int,
            "missing_pct":   float,
            "unique_count":  int,
            # numerical only:
            "min":    float | None,
            "max":    float | None,
            "mean":   float | None,
            "median": float | None,
            "std":    float | None,
            # categorical only:
            "top_values": {value: count, ...}   # top 5 by frequency
        }
    }
}
"""

from typing import Any

import numpy as np
import pandas as pd

# A column with <= this fraction of unique values is treated as categorical
_CATEGORICAL_UNIQUE_THRESHOLD = 0.05
# Absolute cap: numeric columns with <= this many unique values → categorical
_CATEGORICAL_UNIQUE_ABS = 20


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Build a full profile of *df*.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict  (see module docstring for schema)
    """
    rows, cols = df.shape

    # ── Missing values ────────────────────────────────────────────────────
    missing_per_col = df.isnull().sum()
    total_cells = rows * cols
    missing_cells = int(missing_per_col.sum())
    missing_pct = round(missing_cells / total_cells * 100, 2) if total_cells else 0.0

    missing_per_col_dict = {
        col: {
            "count": int(missing_per_col[col]),
            "pct": round(missing_per_col[col] / rows * 100, 2) if rows else 0.0,
        }
        for col in df.columns
    }

    # ── Duplicates ────────────────────────────────────────────────────────
    duplicate_rows = int(df.duplicated().sum())

    # ── Memory ────────────────────────────────────────────────────────────
    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 ** 2), 4)

    # ── Column classification ─────────────────────────────────────────────
    numerical_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    column_profiles: dict[str, dict] = {}

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        missing_count = int(series.isnull().sum())
        missing_col_pct = round(missing_count / rows * 100, 2) if rows else 0.0
        unique_count = int(series.nunique(dropna=True))

        kind = _classify_column(series, rows)

        col_profile: dict[str, Any] = {
            "dtype": dtype_str,
            "kind": kind,
            "missing_count": missing_count,
            "missing_pct": missing_col_pct,
            "unique_count": unique_count,
        }

        if kind == "numerical":
            numerical_cols.append(col)
            numeric_series = pd.to_numeric(series, errors="coerce")
            col_profile.update(
                {
                    "min": _safe_float(numeric_series.min()),
                    "max": _safe_float(numeric_series.max()),
                    "mean": _safe_float(numeric_series.mean()),
                    "median": _safe_float(numeric_series.median()),
                    "std": _safe_float(numeric_series.std()),
                }
            )
        elif kind == "datetime":
            datetime_cols.append(col)
        else:  # categorical
            categorical_cols.append(col)
            top = (
                series.dropna()
                .astype(str)
                .value_counts()
                .head(5)
                .to_dict()
            )
            col_profile["top_values"] = {str(k): int(v) for k, v in top.items()}

        column_profiles[col] = col_profile

    return {
        "shape": {"rows": rows, "cols": cols},
        "memory_mb": memory_mb,
        "duplicate_rows": duplicate_rows,
        "missing": {
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "missing_pct": missing_pct,
            "per_column": missing_per_col_dict,
        },
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "columns": column_profiles,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _classify_column(series: pd.Series, n_rows: int) -> str:
    """Return 'numerical', 'categorical', or 'datetime'."""
    # Explicit datetime dtype
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Try parsing as datetime (object columns that look like dates)
    if series.dtype == object:
        sample = series.dropna().head(50)
        if len(sample) > 0:
            try:
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    return "datetime"
            except Exception:
                pass

    # Numeric dtypes
    if pd.api.types.is_numeric_dtype(series):
        unique_count = series.nunique(dropna=True)
        # Binary columns (0/1, flag-style) are always categorical.
        if unique_count <= 2:
            return "categorical"
        # Low cardinality relative to dataset size → treat as categorical
        # (e.g. ordinal codes, class labels).  Only applies when there are
        # enough rows for the ratio to be meaningful.
        if n_rows >= 10 and unique_count / n_rows <= _CATEGORICAL_UNIQUE_THRESHOLD:
            return "categorical"
        return "numerical"

    # Boolean → categorical
    if pd.api.types.is_bool_dtype(series):
        return "categorical"

    return "categorical"


def _safe_float(value: Any) -> float | None:
    """Convert to Python float; return None for NaN/inf."""
    try:
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None
