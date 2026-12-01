"""
helpers.py — General-purpose helper utilities
"""
import math
from numbers import Real
from typing import Any


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two numbers, returning default if denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def format_number(value: Any, decimals: int = 4) -> str:
    """Format a number to the given decimal places; pass through non-numerics."""
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_metric_value(value: Any, decimals: int = 4, none_text: str = "N/A") -> str:
    """Format numeric metrics cleanly while handling None, bool, NaN/Inf, and strings safely."""
    if value is None:
        return none_text
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, Real):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return none_text
        return format_number(fval, decimals=decimals)
    return str(value)


def truncate_string(s: str, max_len: int = 50) -> str:
    """Truncate a string to max_len characters with ellipsis."""
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."
