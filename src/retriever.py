"""Semantic retrieval over the FAISS index with similarity threshold filtering."""

from __future__ import annotations

from typing import Any

import faiss
from sentence_transformers import SentenceTransformer

from src.embedder import embed_query


def retrieve_context(
    query: str,
    index: faiss.IndexFlatIP,
    metadata: list[dict[str, Any]],
    model: SentenceTransformer | None = None,
    top_k: int = 3,
    threshold: float = 0.30,
) -> list[dict[str, Any]]:
    """Retrieve top-k semantically relevant records above a cosine similarity threshold.

    RAG Step 6: Context retrieval & relevance gating.
    - Encodes the user query using the same normalized embedding model.
    - Searches the FAISS IndexFlatIP index for the top-k highest cosine similarities.
    - Discards any record scoring below `threshold` so irrelevant queries can skip
      the LLM call completely and return an instant refusal.

    Args:
        query: User's natural language question.
        index: Populated FAISS IndexFlatIP index.
        metadata: Metadata records aligned with vectors stored in `index`.
        model: Optional cached SentenceTransformer instance.
        top_k: Maximum number of records to retrieve (clamped to 1..10).
        threshold: Minimum cosine similarity score required to keep a record.

    Returns:
        List of matching record dictionaries augmented with a 'score' float field,
        ordered from highest similarity to lowest. Empty list if none pass threshold.
    """
    if not query or not query.strip() or index.ntotal == 0:
        return []

    clamped_k = max(1, min(int(top_k), 10, index.ntotal))
    query_vector = embed_query(query.strip(), model=model)
    scores, indices = index.search(query_vector, clamped_k)

    results: list[dict[str, Any]] = []
    for raw_score, raw_idx in zip(scores[0], indices[0]):
        if raw_idx < 0 or raw_idx >= len(metadata):
            continue
        similarity = float(raw_score)
        if similarity >= threshold:
            record = dict(metadata[raw_idx])
            record["score"] = similarity
            results.append(record)

    results.sort(key=lambda item: item["score"], reverse=True)
    return results
