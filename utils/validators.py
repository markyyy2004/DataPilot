"""
validators.py — Input validation utilities
"""
import os
from pathlib import Path

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
DEFAULT_MAX_MB = 50


def validate_file_extension(filename: str) -> bool:
    """Return True if the file extension is allowed."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def validate_file_size(file_bytes: int, max_mb: int = DEFAULT_MAX_MB) -> bool:
    """Return True if the file is within the size limit."""
    return file_bytes <= max_mb * 1024 * 1024


def get_max_upload_mb() -> int:
    """Read max upload size from environment, defaulting to 50 MB."""
    try:
        return int(os.getenv("DATAPILOT_MAX_UPLOAD_MB", DEFAULT_MAX_MB))
    except ValueError:
        return DEFAULT_MAX_MB
