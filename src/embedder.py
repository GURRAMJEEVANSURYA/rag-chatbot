"""Embedding generation using sentence-transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model in memory.

    Args:
        model_name: Hugging Face / SentenceTransformers model identifier.

    Returns:
        Loaded SentenceTransformer instance ready for inference.
    """
    return SentenceTransformer(model_name)


def embed_texts(
    texts: Sequence[str],
    model: SentenceTransformer | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Generate L2-normalized float32 embeddings for a list of text chunks.

    RAG Step 4: Dense vector embedding.
    Normalizing embeddings allows cosine similarity to be computed via inner product
    in FAISS (IndexFlatIP).

    Args:
        texts: Sequence of document strings to encode.
        model: Optional pre-loaded SentenceTransformer instance (e.g. from st.cache_resource).
        model_name: Fallback model name if model is not supplied.

    Returns:
        2D numpy float32 array of shape (len(texts), embedding_dim).
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    encoder = model if model is not None else load_embedding_model(model_name)
    embeddings = encoder.encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def embed_query(
    query: str,
    model: SentenceTransformer | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Generate an L2-normalized float32 embedding for a single user query.

    Args:
        query: User question string.
        model: Optional pre-loaded SentenceTransformer instance.
        model_name: Fallback model name if model is not supplied.

    Returns:
        2D numpy float32 array of shape (1, embedding_dim).
    """
    return embed_texts([query], model=model, model_name=model_name)
