"""Convert cleaned tabular records into searchable text chunks and metadata."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _safe_str(value: Any, default: str = "") -> str:
    """Convert a cell value into a clean string, returning default for NA values."""
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text else default


def build_documents(df: pd.DataFrame) -> tuple[list[str], list[dict[str, Any]]]:
    """Convert each row of a cleaned DataFrame into a searchable chunk and metadata dict.

    RAG Step 3: Document preparation.
    - If standard FAQ columns ('question', 'answer') exist, formats each chunk as:
      "Category: {category}\nQuestion: {question}\nAnswer: {answer}"
    - For generic uploaded CSV/JSON files lacking those columns, combines all non-empty
      columns as "column: value" lines so any dataset remains searchable.

    Args:
        df: Cleaned pandas DataFrame with reset index.

    Returns:
        A tuple (texts, metadata_list) where texts[i] corresponds to metadata_list[i].
    """
    texts: list[str] = []
    metadata_list: list[dict[str, Any]] = []

    has_faq_schema = {"question", "answer"}.issubset(df.columns)

    for row_idx, row in df.iterrows():
        record_id = _safe_str(row.get("id"), default=f"ROW-{int(row_idx) + 1:03d}")
        category = _safe_str(row.get("category"), default="General")

        if has_faq_schema:
            question = _safe_str(row.get("question"))
            answer = _safe_str(row.get("answer"))
            chunk_text = (
                f"Category: {category}\n"
                f"Question: {question}\n"
                f"Answer: {answer}"
            )
        else:
            # Generic fallback: join every populated column as "column: value".
            lines = []
            for col in df.columns:
                cell_value = _safe_str(row.get(col))
                if cell_value:
                    lines.append(f"{col}: {cell_value}")
            chunk_text = "\n".join(lines)
            question = _safe_str(row.get("question"), default=chunk_text.splitlines()[0] if lines else "")
            answer = _safe_str(row.get("answer"), default=chunk_text)

        metadata = {
            "id": record_id,
            "category": category,
            "question": question,
            "answer": answer,
            "row_index": int(row_idx),
            "text": chunk_text,
        }

        texts.append(chunk_text)
        metadata_list.append(metadata)

    return texts, metadata_list
