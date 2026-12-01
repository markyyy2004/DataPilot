"""
data_loader.py — Dataset ingestion (CSV / Excel)

Accepts a Streamlit UploadedFile (or any file-like object) and returns a
clean DataFrame plus basic load metadata.  All validation errors are raised
as ValueError with a human-readable message so the UI can display them.
"""

import io
from pathlib import Path
from typing import Any

import pandas as pd

from utils.validators import validate_file_extension, validate_file_size, get_max_upload_mb

# Encodings tried in order for CSV files
_CSV_ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]


def load_dataset(file: Any) -> pd.DataFrame:
    """
    Load a CSV or Excel UploadedFile into a Pandas DataFrame.

    Parameters
    ----------
    file : Streamlit UploadedFile (or any object with .name and .read())

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError  — on unsupported extension, oversized file, empty dataset,
                  or parse failure.
    """
    filename: str = file.name
    raw_bytes: bytes = file.read()

    # --- Validation ---
    if not validate_file_extension(filename):
        ext = Path(filename).suffix or "(none)"
        raise ValueError(
            f"Unsupported file type '{ext}'. Please upload a CSV or Excel file."
        )

    max_mb = get_max_upload_mb()
    if not validate_file_size(len(raw_bytes), max_mb):
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"File is {size_mb:.1f} MB — exceeds the {max_mb} MB limit."
        )

    if len(raw_bytes) == 0:
        raise ValueError("The uploaded file is empty.")

    # --- Parse ---
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = _load_csv(raw_bytes, filename)
    else:  # .xlsx / .xls
        df = _load_excel(raw_bytes, filename)

    # --- Post-parse checks ---
    if df.empty:
        raise ValueError("The file was parsed but contains no data rows.")

    if df.shape[1] == 0:
        raise ValueError("The file was parsed but contains no columns.")

    # Strip leading/trailing whitespace from string column names
    df.columns = [str(c).strip() for c in df.columns]

    return df


def _load_csv(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Try multiple encodings; raise ValueError on failure."""
    last_error: Exception = Exception("Unknown error")
    for encoding in _CSV_ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            return df
        except UnicodeDecodeError as e:
            last_error = e
        except Exception as e:
            raise ValueError(f"Could not parse '{filename}' as CSV: {e}") from e
    raise ValueError(
        f"Could not decode '{filename}'. Tried encodings: {_CSV_ENCODINGS}. "
        f"Last error: {last_error}"
    )


def _load_excel(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load first sheet of an Excel file."""
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
        return df
    except Exception as e:
        raise ValueError(f"Could not parse '{filename}' as Excel: {e}") from e
