"""
test_data_loader.py — Tests for modules/data_loader.py
"""

import io
import pytest
import pandas as pd

from modules.data_loader import load_dataset


# ── Helpers ───────────────────────────────────────────────────────────────────

class FakeFile:
    """Minimal stand-in for a Streamlit UploadedFile."""
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def read(self) -> bytes:
        return self._content


def _csv(content: str) -> bytes:
    return content.encode("utf-8")


def _minimal_csv() -> bytes:
    return _csv("a,b,c\n1,2,3\n4,5,6\n")


def _excel_bytes() -> bytes:
    df = pd.DataFrame({"x": [1, 2], "y": ["foo", "bar"]})
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


# ── Extension validation ───────────────────────────────────────────────────────

def test_rejects_txt_extension():
    f = FakeFile("data.txt", _minimal_csv())
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_dataset(f)


def test_rejects_json_extension():
    f = FakeFile("data.json", b"{}")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_dataset(f)


# ── Empty / bad content ───────────────────────────────────────────────────────

def test_rejects_empty_file():
    f = FakeFile("data.csv", b"")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(f)


def test_rejects_header_only_csv():
    # Header row but no data rows → df.empty is True
    f = FakeFile("data.csv", _csv("col1,col2\n"))
    with pytest.raises(ValueError, match="no data rows"):
        load_dataset(f)


# ── Successful CSV load ───────────────────────────────────────────────────────

def test_loads_valid_csv():
    f = FakeFile("data.csv", _minimal_csv())
    df = load_dataset(f)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 3)
    assert list(df.columns) == ["a", "b", "c"]


def test_csv_column_names_stripped():
    f = FakeFile("data.csv", _csv("  col a  ,  col b  \n1,2\n"))
    df = load_dataset(f)
    assert list(df.columns) == ["col a", "col b"]


def test_loads_latin1_csv():
    # Byte 0xe9 = 'é' in latin-1 but invalid in strict UTF-8
    content = b"name,value\ncaf\xe9,1\n"
    f = FakeFile("data.csv", content)
    df = load_dataset(f)
    assert df.shape[0] == 1


# ── Successful Excel load ─────────────────────────────────────────────────────

def test_loads_valid_xlsx():
    f = FakeFile("data.xlsx", _excel_bytes())
    df = load_dataset(f)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert "x" in df.columns


# ── Size limit ────────────────────────────────────────────────────────────────

def test_rejects_oversized_file(monkeypatch):
    import utils.validators as v
    monkeypatch.setattr(v, "DEFAULT_MAX_MB", 0)  # 0 MB limit
    f = FakeFile("data.csv", _minimal_csv())
    with pytest.raises(ValueError, match="exceeds"):
        load_dataset(f)
