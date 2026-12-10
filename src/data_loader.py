"""Dataset loading, validation, and cleaning utilities for CSV and JSON files."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

logger = logging.getLogger(__name__)

# Standard FAQ column names recognized case-insensitively during normalization.
STANDARD_COLUMNS = {"id", "category", "question", "answer"}


def compute_file_hash(file_source: str | Path | bytes | BinaryIO) -> str:
    """Compute a SHA-256 hex digest for a file path, raw bytes, or binary stream.

    Args:
        file_source: Path to the dataset file, raw bytes, or a seekable binary stream.

    Returns:
        Hexadecimal SHA-256 hash string used to detect dataset changes.
    """
    hasher = hashlib.sha256()

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    if isinstance(file_source, bytes):
        hasher.update(file_source)
        return hasher.hexdigest()

    # Handle file-like objects (e.g., Streamlit UploadedFile) without losing read position.
    current_pos = file_source.tell() if hasattr(file_source, "tell") else None
    if hasattr(file_source, "seek"):
        file_source.seek(0)
    hasher.update(file_source.read())
    if current_pos is not None and hasattr(file_source, "seek"):
        file_source.seek(current_pos)
    return hasher.hexdigest()


def _read_raw_dataframe(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> pd.DataFrame:
    """Read a CSV or JSON dataset into a raw pandas DataFrame.

    Args:
        source: Local file path, raw bytes, or binary file-like stream.
        filename: Optional original filename used to infer format when source is bytes/stream.

    Returns:
        Raw DataFrame loaded from the input source.

    Raises:
        ValueError: If the file extension is unsupported or JSON structure is invalid.
        FileNotFoundError: If a path-based source does not exist.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(path, dtype=str, keep_default_na=True)
        if ext == ".json":
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return _json_payload_to_dataframe(payload)
        raise ValueError(f"Unsupported dataset format '{ext}'. Please provide a .csv or .json file.")

    # Handle in-memory bytes or UploadedFile streams.
    inferred_name = filename or getattr(source, "name", "")
    ext = Path(inferred_name).suffix.lower()

    if isinstance(source, bytes):
        raw_bytes = source
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)

    if ext == ".csv":
        return pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=True)
    if ext == ".json":
        payload = json.loads(raw_bytes.decode("utf-8"))
        return _json_payload_to_dataframe(payload)

    raise ValueError(
        f"Unsupported or unknown dataset format '{ext or 'unknown'}'. "
        "Please upload a .csv or .json file."
    )


def _json_payload_to_dataframe(payload: Any) -> pd.DataFrame:
    """Convert parsed JSON (list of records or dict wrapping records) into a DataFrame.

    Args:
        payload: Parsed JSON object.

    Returns:
        DataFrame with stringified values where present.

    Raises:
        ValueError: If JSON cannot be interpreted as tabular records.
    """
    if isinstance(payload, list):
        return pd.DataFrame(payload, dtype=str)
    if isinstance(payload, dict):
        # Support common wrapper keys such as {"data": [...]} or {"faqs": [...]}.
        for value in payload.values():
            if isinstance(value, list):
                return pd.DataFrame(value, dtype=str)
        return pd.DataFrame([payload], dtype=str)
    raise ValueError("JSON dataset must be a list of objects or an object containing a list.")


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and normalize standard FAQ column casing."""
    renamed: dict[str, str] = {}
    for col in df.columns:
        cleaned = str(col).strip()
        lower = cleaned.lower()
        renamed[col] = lower if lower in STANDARD_COLUMNS else cleaned
    return df.rename(columns=renamed)


def load_and_clean_dataset(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load a CSV or JSON dataset, clean missing/duplicate rows, and return a summary.

    RAG Step 1 & 2: Data ingestion & cleaning.
    - Strips leading/trailing whitespace across all string fields.
    - Drops rows with missing question or answer (or all-empty rows for generic files).
    - Drops duplicate rows based on (question, answer) when present.

    Args:
        source: File path, raw bytes, or binary stream containing CSV or JSON data.
        filename: Optional filename to detect file extension for streams/bytes.

    Returns:
        A tuple of (cleaned_dataframe, cleaning_summary) where cleaning_summary has keys:
        'original_rows', 'missing_removed', 'duplicates_removed', and 'final_rows'.
    """
    df = _read_raw_dataframe(source, filename=filename)
    original_rows = int(len(df))

    df = _normalize_column_names(df)

    # Strip whitespace across all string/object columns and convert blank strings to NA.
    for col in df.columns:
        df[col] = df[col].map(lambda val: val.strip() if isinstance(val, str) else val)
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA})

    # Drop rows with missing question or answer; fall back to dropping empty rows for generic files.
    if {"question", "answer"}.issubset(df.columns):
        df_non_missing = df.dropna(subset=["question", "answer"]).copy()
    else:
        df_non_missing = df.dropna(how="all").copy()

    missing_removed = original_rows - int(len(df_non_missing))

    # Drop duplicate rows based on question + answer if available, otherwise across all columns.
    if {"question", "answer"}.issubset(df_non_missing.columns):
        df_cleaned = df_non_missing.drop_duplicates(subset=["question", "answer"], keep="first").copy()
    else:
        df_cleaned = df_non_missing.drop_duplicates(keep="first").copy()

    duplicates_removed = int(len(df_non_missing)) - int(len(df_cleaned))
    df_cleaned = df_cleaned.reset_index(drop=True)

    summary = {
        "original_rows": original_rows,
        "missing_removed": missing_removed,
        "duplicates_removed": duplicates_removed,
        "final_rows": int(len(df_cleaned)),
    }

    summary_message = (
        f"Dataset cleaning summary -> Original: {summary['original_rows']}, "
        f"Missing removed: {summary['missing_removed']}, "
        f"Duplicates removed: {summary['duplicates_removed']}, "
        f"Final rows: {summary['final_rows']}"
    )
    logger.info(summary_message)
    print(summary_message)

    return df_cleaned, summary
