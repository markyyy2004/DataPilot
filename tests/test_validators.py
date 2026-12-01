"""
test_validators.py — Tests for utils/validators.py
"""
import pytest
from utils.validators import validate_file_extension, validate_file_size


def test_valid_csv():
    assert validate_file_extension("data.csv") is True


def test_valid_xlsx():
    assert validate_file_extension("data.xlsx") is True


def test_valid_xls():
    assert validate_file_extension("data.xls") is True


def test_invalid_extension_txt():
    assert validate_file_extension("data.txt") is False


def test_invalid_extension_json():
    assert validate_file_extension("data.json") is False


def test_case_insensitive_extension():
    assert validate_file_extension("data.CSV") is True
    assert validate_file_extension("data.XLSX") is True


def test_file_size_within_limit():
    assert validate_file_size(10 * 1024 * 1024, max_mb=50) is True  # 10 MB


def test_file_size_at_limit():
    assert validate_file_size(50 * 1024 * 1024, max_mb=50) is True  # exactly 50 MB


def test_file_size_exceeds_limit():
    assert validate_file_size(51 * 1024 * 1024, max_mb=50) is False  # 51 MB
