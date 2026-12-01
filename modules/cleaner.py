"""
cleaner.py — Data Quality Engine

Detects data quality issues and applies user-directed cleaning strategies.
All detection is computed from the data — nothing is hard-coded.

detect_issues() schema
----------------------
{
    "duplicate_rows":          int,
    "duplicate_pct":           float,
    "constant_cols":           [str, ...],
    "high_cardinality_cols":   [str, ...],   # categorical, > HIGH_CARDINALITY threshold
    "missing": {
        "total_missing":   int,
        "total_pct":       float,
        "by_column": { col: {"count": int, "pct": float} }
    },
    "issues": [
        {"type": str, "column": str | None, "message": str, "severity": "info"|"warning"|"error"}
    ]
}

clean_dataset() strategy schema
--------------------------------
{
    "drop_duplicates": bool,
    "missing": {
        "<col_name>": "drop_rows" | "mean" | "median" | "mode" | "ffill" | "bfill" | <constant>
    }
}
"""

from typing import Any

import pandas as pd

HIGH_CARDINALITY_THRESHOLD = 50   # unique values above this → high cardinality


# ── Public API ────────────────────────────────────────────────────────────────

def detect_issues(df: pd.DataFrame) -> dict:
    """
    Analyse *df* for data quality issues.

    Returns
    -------
    dict  (see module docstring for schema)
    """
    if df.empty:
        return _empty_result()

    rows = len(df)
    issues: list[dict] = []

    # ── Duplicates ────────────────────────────────────────────────────────
    dup_count = int(df.duplicated().sum())
    dup_pct = round(dup_count / rows * 100, 2) if rows else 0.0
    if dup_count > 0:
        issues.append({
            "type": "duplicates",
            "column": None,
            "message": f"{dup_count:,} duplicate row(s) detected ({dup_pct:.1f}% of dataset).",
            "severity": "warning",
        })

    # ── Constant columns ──────────────────────────────────────────────────
    constant_cols = [
        col for col in df.columns if df[col].nunique(dropna=True) <= 1
    ]
    for col in constant_cols:
        issues.append({
            "type": "constant_column",
            "column": col,
            "message": f"Column '{col}' has only one unique value and carries no information.",
            "severity": "warning",
        })

    # ── High-cardinality categorical columns ──────────────────────────────
    high_card_cols = []
    for col in df.columns:
        unique = df[col].nunique(dropna=True)
        if df[col].dtype == object and unique > HIGH_CARDINALITY_THRESHOLD:
            high_card_cols.append(col)
            issues.append({
                "type": "high_cardinality",
                "column": col,
                "message": (
                    f"Column '{col}' has {unique:,} unique values. "
                    "High cardinality may limit categorical analysis."
                ),
                "severity": "info",
            })

    # ── Missing values ────────────────────────────────────────────────────
    missing_by_col = {}
    total_missing = 0
    for col in df.columns:
        count = int(df[col].isnull().sum())
        pct = round(count / rows * 100, 2) if rows else 0.0
        missing_by_col[col] = {"count": count, "pct": pct}
        total_missing += count
        if count > 0:
            severity = "error" if pct > 50 else "warning" if pct > 10 else "info"
            issues.append({
                "type": "missing_values",
                "column": col,
                "message": f"Column '{col}' has {count:,} missing value(s) ({pct:.1f}%).",
                "severity": severity,
            })

    total_cells = rows * len(df.columns)
    total_pct = round(total_missing / total_cells * 100, 2) if total_cells else 0.0

    if total_missing == 0:
        issues.append({
            "type": "no_missing",
            "column": None,
            "message": "No missing values detected.",
            "severity": "info",
        })

    return {
        "duplicate_rows": dup_count,
        "duplicate_pct": dup_pct,
        "constant_cols": constant_cols,
        "high_cardinality_cols": high_card_cols,
        "missing": {
            "total_missing": total_missing,
            "total_pct": total_pct,
            "by_column": missing_by_col,
        },
        "issues": issues,
    }


def clean_dataset(df: pd.DataFrame, strategy: dict) -> pd.DataFrame:
    """
    Apply cleaning operations to *df* according to *strategy*.

    Parameters
    ----------
    df       : source DataFrame (not modified in place)
    strategy : dict — see module docstring for schema

    Returns
    -------
    pd.DataFrame  (new object)

    Raises
    ------
    ValueError  on unrecognised strategy keys
    """
    result = df.copy()

    # Drop duplicates
    if strategy.get("drop_duplicates", False):
        result = result.drop_duplicates()

    # Handle missing values per column
    missing_strategy: dict[str, Any] = strategy.get("missing", {})
    cols_to_drop_rows: list[str] = []

    for col, action in missing_strategy.items():
        if col not in result.columns:
            continue
        if result[col].isnull().sum() == 0:
            continue

        if action == "drop_rows":
            cols_to_drop_rows.append(col)
        elif action == "mean":
            fill_val = pd.to_numeric(result[col], errors="coerce").mean()
            result[col] = result[col].fillna(fill_val)
        elif action == "median":
            fill_val = pd.to_numeric(result[col], errors="coerce").median()
            result[col] = result[col].fillna(fill_val)
        elif action == "mode":
            mode_vals = result[col].mode()
            if not mode_vals.empty:
                result[col] = result[col].fillna(mode_vals.iloc[0])
        elif action == "ffill":
            result[col] = result[col].ffill()
        elif action == "bfill":
            result[col] = result[col].bfill()
        else:
            # Treat as a constant fill value
            result[col] = result[col].fillna(action)

    if cols_to_drop_rows:
        result = result.dropna(subset=cols_to_drop_rows)

    result = result.reset_index(drop=True)
    return result


# ── Internal helpers ──────────────────────────────────────────────────────────

def _empty_result() -> dict:
    return {
        "duplicate_rows": 0,
        "duplicate_pct": 0.0,
        "constant_cols": [],
        "high_cardinality_cols": [],
        "missing": {"total_missing": 0, "total_pct": 0.0, "by_column": {}},
        "issues": [{"type": "empty", "column": None,
                    "message": "Dataset is empty.", "severity": "error"}],
    }
