"""End-to-end RAG pipeline combining retrieval gating and grounded LLM generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
from sentence_transformers import SentenceTransformer

from src.embedder import load_embedding_model
from src.llm import (
    DEFAULT_LLM_MODEL,
    REFUSAL_MESSAGE,
    generate_grounded_answer,
)
from src.retriever import retrieve_context
from src.vector_store import get_or_build_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "college_faq.csv"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"


def answer_question(
    question: str,
    k: int = 3,
    threshold: float = 0.30,
    model: str = DEFAULT_LLM_MODEL,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    index: faiss.IndexFlatIP | None = None,
    metadata: list[dict[str, Any]] | None = None,
    embedding_model: SentenceTransformer | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the full RAG pipeline for a single user question.

    RAG Step 8: End-to-end orchestration.
    1. Load/cache the embedding model and FAISS index (unless pre-supplied by the UI).
    2. Retrieve top-k records above the similarity threshold.
    3. If no record meets the threshold, skip the LLM call and return the refusal message.
    4. Otherwise, send ONLY the retrieved records and question to the Groq LLM.

    Args:
        question: User's natural language question.
        k: Number of top records to retrieve (1-10).
        threshold: Minimum cosine similarity score (0.0-1.0).
        model: Groq LLM model name.
        dataset_path: Dataset path used when building/verifying the default index.
        index_dir: Directory for cached FAISS index artifacts.
        index: Optional pre-loaded FAISS index (used by Streamlit session state).
        metadata: Optional pre-loaded metadata list matching `index`.
        embedding_model: Optional pre-loaded SentenceTransformer instance.

    Returns:
        Dictionary with keys:
        - 'answer' (str): Grounded LLM response, refusal message, or friendly error.
        - 'sources' (list[dict]): Retrieved records with similarity 'score'.
        - 'is_refusal' (bool): True if the answer refuses due to missing dataset info.
        - 'error' (str | None): Non-None if an API/configuration error occurred.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return {
            "answer": "Please enter a question so I can search the dataset.",
            "sources": [],
            "is_refusal": True,
            "error": None,
        }

    # Step 1: Ensure embedding model and vector index are ready.
    encoder = embedding_model if embedding_model is not None else load_embedding_model()
    if index is None or metadata is None:
        index, metadata, _, _ = get_or_build_index(
            dataset_path=dataset_path,
            index_dir=index_dir,
            embedding_model=encoder,
        )

    # Step 2: Semantic retrieval with similarity threshold gating.
    retrieved_records = retrieve_context(
        query=cleaned_question,
        index=index,
        metadata=metadata,
        model=encoder,
        top_k=k,
        threshold=threshold,
    )

    # Step 3: Short-circuit refusal when no retrieved record passes the threshold.
    if not retrieved_records:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "is_refusal": True,
            "error": None,
        }

    # Step 4: Generate grounded answer strictly from retrieved records.
    answer_text, error_msg = generate_grounded_answer(
        question=cleaned_question,
        records=retrieved_records,
        model=model,
        api_key=api_key,
    )

    is_refusal = REFUSAL_MESSAGE.lower() in answer_text.lower()

    return {
        "answer": answer_text,
        "sources": retrieved_records,
        "is_refusal": is_refusal,
        "error": error_msg,
    }
