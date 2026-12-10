"""Unit and integration tests for the Grounded RAG FAQ Chatbot pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.data_loader import load_and_clean_dataset
from src.document_builder import build_documents
from src.llm import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    build_user_message,
    generate_grounded_answer,
)
from src.rag_pipeline import DEFAULT_DATASET_PATH, answer_question
from src.retriever import retrieve_context
from src.vector_store import build_index, get_or_build_index


class TestDataLoaderAndDocuments(unittest.TestCase):
    """Verify CSV/JSON loading, cleaning summary, and document chunking."""

    def test_college_faq_cleaning_counts(self) -> None:
        df, summary = load_and_clean_dataset(DEFAULT_DATASET_PATH)
        self.assertEqual(summary["original_rows"], 65)
        self.assertEqual(summary["missing_removed"], 2)
        self.assertEqual(summary["duplicates_removed"], 3)
        self.assertEqual(summary["final_rows"], 60)
        self.assertEqual(len(df), 60)

    def test_json_generic_schema_cleaning_and_chunking(self) -> None:
        payload = [
            {"course": " B.Tech CSE ", "duration": "4 years"},
            {"course": "B.Tech CSE", "duration": "4 years"},
            {"course": "   ", "duration": ""},
        ]
        df, summary = load_and_clean_dataset(
            json.dumps(payload).encode("utf-8"),
            filename="courses.json",
        )
        self.assertEqual(
            summary,
            {"original_rows": 3, "missing_removed": 1, "duplicates_removed": 1, "final_rows": 1},
        )
        texts, metadata = build_documents(df)
        self.assertEqual(len(texts), 1)
        self.assertIn("course: B.Tech CSE", texts[0])
        self.assertIn("duration: 4 years", texts[0])
        self.assertEqual(metadata[0]["row_index"], 0)


class TestVectorStoreAndRetriever(unittest.TestCase):
    """Verify FAISS IndexFlatIP search, threshold gating, and hash-based rebuilding."""

    def test_index_auto_rebuilds_when_dataset_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "faq.csv"
            idx_dir = tmp_path / "index"

            csv_path.write_text(
                'id,category,question,answer\nGIT-1,Fees,Tuition?,"INR 1,45,000 per year."\n',
                encoding="utf-8",
            )
            idx1, _, _, _ = get_or_build_index(csv_path, index_dir=idx_dir)
            self.assertEqual(idx1.ntotal, 1)

            # Modify dataset file -> hash changes -> index must rebuild automatically.
            csv_path.write_text(
                "id,category,question,answer\n"
                'GIT-1,Fees,Tuition?,"INR 1,45,000 per year."\n'
                "GIT-2,Library,Hours?,8 AM to 11 PM.\n",
                encoding="utf-8",
            )
            idx2, meta2, _, _ = get_or_build_index(csv_path, index_dir=idx_dir)
            self.assertEqual(idx2.ntotal, 2)
            self.assertEqual(len(meta2), 2)

    def test_threshold_gating_filters_low_similarity(self) -> None:
        vec_a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        index = build_index(vec_a)
        metadata = [
            {"id": "A", "category": "Cat", "question": "Q1", "answer": "A1", "text": "T1"},
            {"id": "B", "category": "Cat", "question": "Q2", "answer": "A2", "text": "T2"},
        ]

        with patch("src.retriever.embed_query", return_value=np.array([[0.1, 0.05]], dtype=np.float32)):
            results = retrieve_context("unrelated", index=index, metadata=metadata, top_k=2, threshold=0.30)
        self.assertEqual(results, [])


class TestLLMAndPipelineGrounding(unittest.TestCase):
    """Verify strict prompt rules, error handling, and pipeline short-circuit refusal."""

    def test_prompt_contains_mandatory_grounding_rules(self) -> None:
        self.assertIn("Answer using only the retrieved context.", SYSTEM_PROMPT)
        self.assertIn(REFUSAL_MESSAGE, SYSTEM_PROMPT)
        self.assertIn("[Source: ID]", SYSTEM_PROMPT)

        msg = build_user_message(
            "What is the fee?",
            [{"id": "GIT-007", "text": "Category: Fees\nQuestion: Fee?\nAnswer: 145000"}],
        )
        self.assertTrue(msg.startswith("Context:\n1. [ID: GIT-007]"))
        self.assertIn("\n\nQuestion: What is the fee?\n\nAnswer:", msg)

    def test_missing_api_key_returns_friendly_error(self) -> None:
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}, clear=False):
            text, err = generate_grounded_answer(
                "What is the fee?",
                [{"id": "GIT-007", "text": "Fee is 145000"}],
                api_key="",
            )
        self.assertIsNotNone(err)
        self.assertIn("GROQ_API_KEY", text)

    def test_pipeline_skips_llm_when_below_threshold(self) -> None:
        vec = np.array([[1.0, 0.0]], dtype=np.float32)
        index = build_index(vec)
        metadata = [{"id": "GIT-001", "category": "Admissions", "question": "Q", "answer": "A", "text": "T"}]

        with patch("src.retriever.embed_query", return_value=np.array([[0.05, 0.0]], dtype=np.float32)), \
             patch("src.rag_pipeline.generate_grounded_answer") as mock_llm:
            result = answer_question(
                "Who won the World Cup?",
                k=3,
                threshold=0.30,
                index=index,
                metadata=metadata,
                embedding_model=MagicMock(),
            )
        mock_llm.assert_not_called()
        self.assertEqual(result["answer"], REFUSAL_MESSAGE)
        self.assertTrue(result["is_refusal"])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
