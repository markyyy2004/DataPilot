"""
test_helpers.py — Tests for utils/helpers.py
"""
import pytest
from utils.helpers import safe_divide, format_number, format_metric_value, truncate_string


def test_safe_divide_normal():
    assert safe_divide(10, 2) == 5.0


def test_safe_divide_by_zero():
    assert safe_divide(10, 0) == 0.0


def test_safe_divide_custom_default():
    assert safe_divide(10, 0, default=-1.0) == -1.0


def test_format_number_float():
    assert format_number(3.14159) == "3.1416"


def test_format_number_int():
    assert format_number(42) == "42.0000"


def test_format_number_non_numeric():
    assert format_number("n/a") == "n/a"


def test_truncate_short_string():
    assert truncate_string("hello", 50) == "hello"


def test_truncate_long_string():
    result = truncate_string("a" * 60, 50)
    assert len(result) == 50
    assert result.endswith("...")


def test_truncate_exact_length():
    assert truncate_string("a" * 50, 50) == "a" * 50


def test_format_metric_value_handles_numeric_and_non_numeric():
    assert format_metric_value(0.875) == "0.8750"
    assert format_metric_value(3) == "3.0000"
    assert format_metric_value("binary") == "binary"
    assert format_metric_value(True) == "True"
    assert format_metric_value(None) == "N/A"
    assert format_metric_value(None, none_text="—") == "—"
    assert format_metric_value(float("nan")) == "N/A"
    assert format_metric_value(float("inf")) == "N/A"
