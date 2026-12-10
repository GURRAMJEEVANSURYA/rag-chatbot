"""Streamlit UI for the Greenfield Institute of Technology RAG FAQ Chatbot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluate import DEFAULT_TEST_FILE, run_evaluation
from src.data_loader import compute_file_hash
from src.embedder import load_embedding_model
from src.llm import AVAILABLE_LLM_MODELS, is_api_key_configured
from src.rag_pipeline import DEFAULT_DATASET_PATH, DEFAULT_INDEX_DIR, answer_question
from src.vector_store import build_index_from_source, get_or_build_index

st.set_page_config(
    page_title="Greenfield Tech FAQ Chatbot (RAG)",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading sentence-transformer embedding model...")
def get_cached_embedding_model():
    """Load and cache the SentenceTransformer model once across Streamlit reruns."""
    return load_embedding_model()


@st.cache_resource(show_spinner="Preparing FAISS vector index...")
def get_default_vector_store():
    """Load or build the default dataset FAISS index and cache it in memory."""
    encoder = get_cached_embedding_model()
    return get_or_build_index(
        dataset_path=DEFAULT_DATASET_PATH,
        index_dir=DEFAULT_INDEX_DIR,
        embedding_model=encoder,
    )


def _init_session_state() -> None:
    """Initialize chat history and active dataset state in st.session_state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "custom_store" not in st.session_state:
        st.session_state.custom_store = None
    if "custom_file_hash" not in st.session_state:
        st.session_state.custom_file_hash = None
    if "show_preview" not in st.session_state:
        st.session_state.show_preview = False
    if "eval_results" not in st.session_state:
        st.session_state.eval_results = None


def _render_sources(sources: list[dict]) -> None:
    """Render retrieved source chunks with IDs, categories, and similarity progress bars."""
    with st.expander(f"Sources ({len(sources)} retrieved)", expanded=False):
        if not sources:
            st.info("No records passed the similarity threshold.")
            return
        for idx, src in enumerate(sources, start=1):
            score = max(0.0, min(1.0, float(src.get("score", 0.0))))
            st.markdown(
                f"**{idx}. [{src.get('id', 'N/A')}] — {src.get('category', 'General')}** "
                f"(Similarity: `{score:.1%}`)"
            )
            st.progress(score)
            if src.get("question") and src.get("answer"):
                st.caption(f"Q: {src['question']}")
                st.write(src["answer"])
            else:
                st.text(src.get("text", ""))
            if idx < len(sources):
                st.divider()


def main() -> None:
    """Render the Streamlit sidebar, Chat view, and Evaluation view."""
    _init_session_state()
    encoder = get_cached_embedding_model()

    # Load default index initially; switch to uploaded dataset index if present.
    default_index, default_metadata, default_summary, default_df = get_default_vector_store()

    # --- SIDEBAR CONTROLS ---
    with st.sidebar:
        st.header("RAG Configuration")

        if not is_api_key_configured():
            st.warning(
                "GROQ_API_KEY is missing or still set to `your_key_here`. "
                "Add your key from console.groq.com to `.env` to enable LLM answers."
            )

        selected_model = st.selectbox(
            "Groq LLM Model",
            options=AVAILABLE_LLM_MODELS,
            index=0,
            help="Choose which Groq-hosted model generates grounded answers.",
        )

        top_k = st.slider(
            "Top-k Retrieved Records",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
        )

        threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
            help="Records below this cosine similarity are ignored. If none pass, the LLM call is skipped.",
        )

        st.divider()
        st.subheader("Dataset Management")
        uploaded_file = st.file_uploader(
            "Upload your own dataset (CSV or JSON)",
            type=["csv", "json"],
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            uploaded_hash = compute_file_hash(raw_bytes)
            if st.session_state.custom_file_hash != uploaded_hash:
                try:
                    with st.spinner("Cleaning uploaded dataset and rebuilding FAISS index..."):
                        idx, meta, summary, df_clean, _ = build_index_from_source(
                            source=raw_bytes,
                            filename=uploaded_file.name,
                            embedding_model=encoder,
                            save_to_disk=False,
                        )
                    st.session_state.custom_store = (idx, meta, summary, df_clean, uploaded_file.name)
                    st.session_state.custom_file_hash = uploaded_hash
                except Exception as exc:
                    st.error(f"Failed to load uploaded dataset: {exc}")
        elif st.session_state.custom_store is not None:
            st.session_state.custom_store = None
            st.session_state.custom_file_hash = None

        if st.session_state.custom_store is not None:
            active_index, active_metadata, active_summary, active_df, active_name = st.session_state.custom_store
        else:
            active_index, active_metadata, active_summary, active_df = (
                default_index,
                default_metadata,
                default_summary,
                default_df,
            )
            active_name = Path(DEFAULT_DATASET_PATH).name

        st.info(f"**Active Dataset:** `{active_name}`\n\n**Indexed Records:** {len(active_metadata)}")

        if active_summary:
            st.caption(
                f"Cleaning summary: {active_summary.get('original_rows', 0)} raw -> "
                f"{active_summary.get('missing_removed', 0)} missing removed, "
                f"{active_summary.get('duplicates_removed', 0)} duplicates removed -> "
                f"{active_summary.get('final_rows', len(active_metadata))} final"
            )

        col_preview, col_clear = st.columns(2)
        with col_preview:
            if st.button("Preview Data", use_container_width=True):
                st.session_state.show_preview = not st.session_state.show_preview
        with col_clear:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    # --- MAIN HEADER ---
    st.title("Greenfield Institute of Technology — FAQ Chatbot")
    st.caption(
        "Strictly grounded Retrieval-Augmented Generation (RAG) assistant. "
        "Answers are generated solely from the indexed dataset and cite source IDs."
    )

    if st.session_state.show_preview:
        with st.expander("Dataset Preview", expanded=True):
            preview_cols = [c for c in ["id", "category", "question", "answer"] if c in active_df.columns]
            st.dataframe(active_df[preview_cols] if preview_cols else active_df, use_container_width=True)

    # Navigation selector so st.chat_input only appears on the Chat view.
    active_page = st.radio(
        "Section",
        options=["Chat", "Evaluation"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if active_page == "Chat":
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    _render_sources(message["sources"])

        user_prompt = st.chat_input("Ask a question about Greenfield Institute of Technology...")
        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching dataset and generating grounded answer..."):
                    result = answer_question(
                        question=user_prompt,
                        k=top_k,
                        threshold=threshold,
                        model=selected_model,
                        index=active_index,
                        metadata=active_metadata,
                        embedding_model=encoder,
                    )

                if result.get("error"):
                    st.error(result["answer"])
                else:
                    st.markdown(result["answer"])
                _render_sources(result["sources"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
    else:
        st.subheader("Evaluation")
        st.write(
            "Run the benchmark suite (`tests/test_questions.json`) against the active settings "
            "to measure retrieval accuracy and strict grounding."
        )

        if st.button("Run Evaluation Suite", type="primary"):
            with st.spinner("Running evaluation questions through the RAG pipeline..."):
                results_df, metrics = run_evaluation(
                    test_file=DEFAULT_TEST_FILE,
                    k=top_k,
                    threshold=threshold,
                    model=selected_model,
                    index=active_index,
                    metadata=active_metadata,
                    embedding_model=encoder,
                )
            st.session_state.eval_results = (results_df, metrics)

        if st.session_state.eval_results is not None:
            results_df, metrics = st.session_state.eval_results
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall Retrieval Accuracy", f"{metrics['overall_retrieval_pct']:.1f}%")
            m2.metric("In-Dataset Retrieval Accuracy", f"{metrics['in_dataset_retrieval_pct']:.1f}%")
            m3.metric("Overall Grounding Accuracy", f"{metrics['overall_grounding_pct']:.1f}%")
            m4.metric("Out-of-Dataset Refusal", f"{metrics['out_of_dataset_refusal_pct']:.1f}%")

            display_cols = [
                "Question",
                "Type",
                "Expected Answer",
                "Actual Answer",
                "Retrieved Correctly",
                "Correctly Grounded",
            ]
            st.dataframe(results_df[display_cols], use_container_width=True)
            st.success("Saved `evaluation_results.csv` and regenerated `TEST_REPORT.md`.")


if __name__ == "__main__":
    main()
