"""Automated evaluation runner for retrieval accuracy, grounding, and answer quality."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.llm import DEFAULT_LLM_MODEL, REFUSAL_MESSAGE
from src.rag_pipeline import DEFAULT_DATASET_PATH, DEFAULT_INDEX_DIR, answer_question

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TEST_FILE = PROJECT_ROOT / "tests" / "test_questions.json"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "evaluation_results.csv"
DEFAULT_REPORT_MD = PROJECT_ROOT / "TEST_REPORT.md"

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "per", "that", "the", "to", "with",
}


def _escape_md(text: str) -> str:
    """Escape pipe characters and normalize newlines for clean Markdown table cells."""
    return str(text).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _tokenize_key_terms(text: str) -> set[str]:
    """Extract normalized alphanumeric key terms from an answer string."""
    tokens = re.findall(r"[a-z0-9]+(?:[.:/-][a-z0-9]+)*", text.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1}


def compute_answer_quality(
    q_type: str,
    expected_answer: str,
    actual_answer: str,
    correctly_grounded: bool,
    has_api_error: bool,
) -> float:
    """Score answer quality on a 0.0-1.0 scale combining grounding and key-fact recall.

    - Out-of-dataset questions score 1.0 when they return the refusal message, else 0.0.
    - In-dataset questions return 0.0 on API error or ungrounded refusal; otherwise combine
      token overlap against the expected answer (70%) with citation compliance (30%).
    """
    if has_api_error:
        return 0.0
    if q_type == "out-of-dataset":
        return 1.0 if REFUSAL_MESSAGE.lower() in actual_answer.lower() else 0.0
    if REFUSAL_MESSAGE.lower() in actual_answer.lower():
        return 0.0

    expected_terms = _tokenize_key_terms(expected_answer)
    actual_terms = _tokenize_key_terms(actual_answer)
    recall = len(expected_terms & actual_terms) / len(expected_terms) if expected_terms else 1.0
    citation_bonus = 0.30 if correctly_grounded else 0.0
    return round(min(1.0, 0.70 * recall + citation_bonus), 3)


def evaluate_single_case(
    case: dict[str, Any],
    k: int = 3,
    threshold: float = 0.30,
    model: str = DEFAULT_LLM_MODEL,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    index: Any = None,
    metadata: list[dict[str, Any]] | None = None,
    embedding_model: Any = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Evaluate one test question against the RAG pipeline for retrieval and grounding."""
    question = case["question"]
    q_type = case["type"]
    expected_answer = case["expected_answer"]
    expected_source_id = case.get("expected_source_id")

    result = answer_question(
        question=question,
        k=k,
        threshold=threshold,
        model=model,
        dataset_path=dataset_path,
        index_dir=index_dir,
        index=index,
        metadata=metadata,
        embedding_model=embedding_model,
        api_key=api_key,
    )

    actual_answer = result["answer"]
    sources = result["sources"]
    retrieved_ids = [src.get("id") for src in sources]
    has_api_error = result.get("error") is not None

    # Check retrieval accuracy:
    # - In-dataset: expected_source_id must appear in the retrieved top-k records.
    # - Out-of-dataset: retrieval is accurate when no irrelevant record passes threshold.
    if expected_source_id is not None:
        retrieved_correctly = expected_source_id in retrieved_ids
    else:
        retrieved_correctly = len(sources) == 0

    # Check grounding accuracy:
    # - Out-of-dataset: answer must contain the refusal sentence.
    # - In-dataset: answer must not be a refusal, must not be an API error, and must cite expected_source_id.
    if q_type == "out-of-dataset":
        correctly_grounded = REFUSAL_MESSAGE.lower() in actual_answer.lower()
    else:
        correctly_grounded = (
            not has_api_error
            and not result["is_refusal"]
            and expected_source_id is not None
            and expected_source_id in actual_answer
        )

    answer_quality = compute_answer_quality(
        q_type=q_type,
        expected_answer=expected_answer,
        actual_answer=actual_answer,
        correctly_grounded=correctly_grounded,
        has_api_error=has_api_error,
    )

    return {
        "Question": question,
        "Type": q_type,
        "Expected Answer": expected_answer,
        "Expected Source ID": expected_source_id or "None",
        "Retrieved IDs": ", ".join(str(rid) for rid in retrieved_ids) if retrieved_ids else "None",
        "Top Score": round(float(sources[0]["score"]), 4) if sources else 0.0,
        "Actual Answer": actual_answer,
        "Retrieved Correctly": "Yes" if retrieved_correctly else "No",
        "Correctly Grounded": "Yes" if correctly_grounded else "No",
        "Answer Quality (%)": round(answer_quality * 100, 1),
        "Error": result.get("error") or "",
    }


def compute_summary_metrics(results_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute overall and per-category accuracy percentages from evaluation results."""
    total = int(len(results_df))
    if total == 0:
        return {
            "total": 0,
            "overall_retrieval_pct": 0.0,
            "in_dataset_retrieval_pct": 0.0,
            "overall_grounding_pct": 0.0,
            "out_of_dataset_refusal_pct": 0.0,
            "avg_answer_quality_pct": 0.0,
        }

    overall_retrieval_pct = float((results_df["Retrieved Correctly"] == "Yes").mean() * 100)
    overall_grounding_pct = float((results_df["Correctly Grounded"] == "Yes").mean() * 100)
    avg_answer_quality_pct = float(results_df["Answer Quality (%)"].mean())

    in_dataset = results_df[results_df["Type"] != "out-of-dataset"]
    in_dataset_retrieval_pct = (
        float((in_dataset["Retrieved Correctly"] == "Yes").mean() * 100)
        if not in_dataset.empty
        else 0.0
    )

    out_of_dataset = results_df[results_df["Type"] == "out-of-dataset"]
    out_of_dataset_refusal_pct = (
        float((out_of_dataset["Correctly Grounded"] == "Yes").mean() * 100)
        if not out_of_dataset.empty
        else 0.0
    )

    return {
        "total": total,
        "overall_retrieval_pct": round(overall_retrieval_pct, 1),
        "in_dataset_retrieval_pct": round(in_dataset_retrieval_pct, 1),
        "overall_grounding_pct": round(overall_grounding_pct, 1),
        "out_of_dataset_refusal_pct": round(out_of_dataset_refusal_pct, 1),
        "avg_answer_quality_pct": round(avg_answer_quality_pct, 1),
    }


def compute_type_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compare retrieval accuracy, grounding accuracy, and answer quality per question type."""
    if results_df.empty:
        return pd.DataFrame(
            columns=["Type", "Count", "Retrieval Accuracy (%)", "Grounding Accuracy (%)", "Answer Quality (%)"]
        )

    rows = []
    for q_type in ["factual", "paraphrased", "out-of-dataset"]:
        subset = results_df[results_df["Type"] == q_type]
        if subset.empty:
            continue
        rows.append(
            {
                "Type": q_type,
                "Count": int(len(subset)),
                "Retrieval Accuracy (%)": round(float((subset["Retrieved Correctly"] == "Yes").mean() * 100), 1),
                "Grounding Accuracy (%)": round(float((subset["Correctly Grounded"] == "Yes").mean() * 100), 1),
                "Answer Quality (%)": round(float(subset["Answer Quality (%)"].mean()), 1),
            }
        )
    return pd.DataFrame(rows)


def generate_markdown_report(
    results_df: pd.DataFrame,
    metrics: dict[str, float | int],
    model: str,
    k: int,
    threshold: float,
    output_path: str | Path = DEFAULT_REPORT_MD,
) -> str:
    """Format and write TEST_REPORT.md containing summary stats and per-question results."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# RAG Chatbot Evaluation Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Model:** `{model}`",
        f"- **Top-k:** `{k}`",
        f"- **Similarity Threshold:** `{threshold:.2f}`",
        f"- **Total Questions:** `{metrics['total']}`",
        "",
        "## Summary Metrics",
        "",
        f"- **Overall Retrieval Accuracy:** {metrics['overall_retrieval_pct']:.1f}%",
        f"- **In-Dataset Retrieval Accuracy (Factual + Paraphrased):** {metrics['in_dataset_retrieval_pct']:.1f}%",
        f"- **Overall Grounding Accuracy:** {metrics['overall_grounding_pct']:.1f}%",
        f"- **Out-of-Dataset Refusal Accuracy:** {metrics['out_of_dataset_refusal_pct']:.1f}%",
        f"- **Average Answer Quality Score:** {metrics['avg_answer_quality_pct']:.1f}%",
        "",
        "## Detailed Results",
        "",
        "| # | Question | Type | Expected Answer | Actual Answer | Retrieved Correctly (Yes/No) | Correctly Grounded (Yes/No) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for idx, row in results_df.iterrows():
        lines.append(
            f"| {int(idx) + 1} "
            f"| {_escape_md(row['Question'])} "
            f"| {row['Type']} "
            f"| {_escape_md(row['Expected Answer'])} "
            f"| {_escape_md(row['Actual Answer'])} "
            f"| {row['Retrieved Correctly']} "
            f"| {row['Correctly Grounded']} |"
        )

    report_text = "\n".join(lines) + "\n"
    Path(output_path).write_text(report_text, encoding="utf-8")
    return report_text


def run_evaluation(
    test_file: str | Path = DEFAULT_TEST_FILE,
    k: int = 3,
    threshold: float = 0.30,
    model: str = DEFAULT_LLM_MODEL,
    results_csv_path: str | Path | None = DEFAULT_RESULTS_CSV,
    report_md_path: str | Path | None = DEFAULT_REPORT_MD,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    index: Any = None,
    metadata: list[dict[str, Any]] | None = None,
    embedding_model: Any = None,
    api_key: str | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Run all test cases, compute metrics, and optionally save CSV and Markdown report."""
    with Path(test_file).open("r", encoding="utf-8") as handle:
        test_cases = json.load(handle)

    rows = [
        evaluate_single_case(
            case=case,
            k=k,
            threshold=threshold,
            model=model,
            dataset_path=dataset_path,
            index_dir=index_dir,
            index=index,
            metadata=metadata,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        for case in test_cases
    ]

    results_df = pd.DataFrame(rows)
    metrics = compute_summary_metrics(results_df)

    if results_csv_path is not None:
        results_df.to_csv(results_csv_path, index=False, encoding="utf-8")
    if report_md_path is not None:
        generate_markdown_report(
            results_df=results_df,
            metrics=metrics,
            model=model,
            k=k,
            threshold=threshold,
            output_path=report_md_path,
        )

    return results_df, metrics


if __name__ == "__main__":
    df, summary = run_evaluation()
    print("\n=== Evaluation Summary ===")
    print(f"Total Questions: {summary['total']}")
    print(f"Overall Retrieval Accuracy: {summary['overall_retrieval_pct']:.1f}%")
    print(f"In-Dataset Retrieval Accuracy: {summary['in_dataset_retrieval_pct']:.1f}%")
    print(f"Overall Grounding Accuracy: {summary['overall_grounding_pct']:.1f}%")
    print(f"Out-of-Dataset Refusal Accuracy: {summary['out_of_dataset_refusal_pct']:.1f}%")
    print(f"Average Answer Quality Score: {summary['avg_answer_quality_pct']:.1f}%")
    print(f"Saved results to {DEFAULT_RESULTS_CSV} and {DEFAULT_REPORT_MD}")
