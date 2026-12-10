"""FAISS vector store management with hash-based automatic index rebuilding."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, BinaryIO

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.data_loader import compute_file_hash, load_and_clean_dataset
from src.document_builder import build_documents
from src.embedder import embed_texts

logger = logging.getLogger(__name__)

INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "metadata.json"


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FAISS IndexFlatIP vector index from L2-normalized embeddings.

    RAG Step 5: Vector indexing.
    Since embeddings are normalized to unit length, inner product (IndexFlatIP)
    is mathematically identical to cosine similarity.

    Args:
        embeddings: 2D float32 numpy array of shape (n_docs, embedding_dim).

    Returns:
        Populated faiss.IndexFlatIP instance.

    Raises:
        ValueError: If embeddings array is empty or not 2-dimensional.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Cannot build FAISS index from empty or non-2D embeddings.")

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    return index


def save_index(
    index: faiss.IndexFlatIP,
    metadata: list[dict[str, Any]],
    dataset_hash: str,
    index_dir: str | Path = "index",
    cleaning_summary: dict[str, int] | None = None,
) -> None:
    """Persist the FAISS index, document metadata, and dataset hash to disk.

    Args:
        index: Built FAISS index.
        metadata: List of per-document metadata dictionaries aligned with index rows.
        dataset_hash: SHA-256 hash of the source dataset used to build this index.
        index_dir: Target directory for saved index artifacts.
        cleaning_summary: Optional cleaning statistics to cache alongside metadata.
    """
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(target_dir / INDEX_FILENAME))

    payload = {
        "dataset_hash": dataset_hash,
        "cleaning_summary": cleaning_summary or {},
        "metadata": metadata,
    }
    with (target_dir / METADATA_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_index(
    index_dir: str | Path = "index",
) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]], str | None, dict[str, int]]:
    """Load a persisted FAISS index and metadata bundle from disk.

    Args:
        index_dir: Directory containing faiss.index and metadata.json.

    Returns:
        Tuple of (faiss_index, metadata_list, dataset_hash, cleaning_summary).

    Raises:
        FileNotFoundError: If either index or metadata file is missing.
    """
    source_dir = Path(index_dir)
    index_path = source_dir / INDEX_FILENAME
    metadata_path = source_dir / METADATA_FILENAME

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Saved index not found in '{source_dir}'.")

    index = faiss.read_index(str(index_path))
    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    metadata = payload.get("metadata", [])
    dataset_hash = payload.get("dataset_hash")
    cleaning_summary = payload.get("cleaning_summary", {})
    return index, metadata, dataset_hash, cleaning_summary


def build_index_from_source(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
    index_dir: str | Path = "index",
    embedding_model: SentenceTransformer | None = None,
    save_to_disk: bool = True,
) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]], dict[str, int], pd.DataFrame, str]:
    """Load, clean, chunk, embed, and index a dataset from path, bytes, or stream.

    Args:
        source: Dataset path, bytes, or binary stream.
        filename: Optional filename to detect CSV/JSON format for streams/bytes.
        index_dir: Directory where index artifacts are persisted if save_to_disk is True.
        embedding_model: Optional pre-loaded SentenceTransformer model.
        save_to_disk: Whether to write the index and metadata to index_dir.

    Returns:
        Tuple of (index, metadata, cleaning_summary, cleaned_df, dataset_hash).
    """
    dataset_hash = compute_file_hash(source)
    df_cleaned, summary = load_and_clean_dataset(source, filename=filename)
    if df_cleaned.empty:
        raise ValueError("The cleaned dataset contains 0 valid records.")

    texts, metadata = build_documents(df_cleaned)
    embeddings = embed_texts(texts, model=embedding_model)
    index = build_index(embeddings)

    if save_to_disk:
        save_index(
            index=index,
            metadata=metadata,
            dataset_hash=dataset_hash,
            index_dir=index_dir,
            cleaning_summary=summary,
        )

    return index, metadata, summary, df_cleaned, dataset_hash


def get_or_build_index(
    dataset_path: str | Path,
    index_dir: str | Path = "index",
    embedding_model: SentenceTransformer | None = None,
) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]], dict[str, int], pd.DataFrame]:
    """Return a cached FAISS index if the dataset hash matches, otherwise rebuild it.

    Automatically detects dataset edits by comparing the current file SHA-256 hash
    with the hash saved inside index/metadata.json.

    Args:
        dataset_path: Path to the CSV or JSON dataset file.
        index_dir: Directory containing persisted index artifacts.
        embedding_model: Optional pre-loaded SentenceTransformer model.

    Returns:
        Tuple of (faiss_index, metadata_list, cleaning_summary, cleaned_df).
    """
    current_hash = compute_file_hash(dataset_path)
    target_dir = Path(index_dir)

    if (target_dir / INDEX_FILENAME).exists() and (target_dir / METADATA_FILENAME).exists():
        try:
            index, metadata, saved_hash, cached_summary = load_index(target_dir)
            if saved_hash == current_hash and len(metadata) == index.ntotal:
                logger.info("Dataset hash unchanged (%s). Loaded existing FAISS index.", current_hash[:8])
                df_cached = pd.DataFrame(metadata)
                return index, metadata, cached_summary, df_cached
            logger.info("Dataset changed; rebuilding FAISS index...")
        except Exception as exc:
            logger.warning("Failed to load cached index (%s); rebuilding...", exc)

    index, metadata, summary, df_cleaned, _ = build_index_from_source(
        source=dataset_path,
        index_dir=index_dir,
        embedding_model=embedding_model,
        save_to_disk=True,
    )
    return index, metadata, summary, df_cleaned
