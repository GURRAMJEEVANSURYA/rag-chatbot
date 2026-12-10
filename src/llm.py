"""Groq LLM client and strictly grounded prompt formatting."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

# Load environment variables from project .env (never hardcode API keys).
_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_project_env() -> None:
    """Load environment variables from the project root .env file if present."""
    if _PROJECT_ENV_PATH.exists():
        load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)


_load_project_env()

DEFAULT_LLM_MODEL = "openai/gpt-oss-20b"
AVAILABLE_LLM_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

# Exact grounded system prompt mandated by the specification.
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about a dataset. "
    "Answer using only the retrieved context. If the context does not contain the answer, "
    'say: "I could not find this information in the provided dataset." '
    "Do not invent facts. Do not use your general knowledge. "
    "When you answer, mention the source record ID(s) you used in the format [Source: ID]."
)


def _resolve_api_key(override_key: str | None = None) -> str:
    """Resolve GROQ_API_KEY from runtime override, .env/environment, or Streamlit Secrets."""
    if override_key and override_key.strip():
        return override_key.strip()

    _load_project_env()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass

    return ""


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available."""
    api_key = _resolve_api_key()
    return bool(api_key) and api_key != "your_key_here"


def format_context_records(records: list[dict[str, Any]]) -> str:
    """Format retrieved records into numbered blocks with explicit IDs for the LLM prompt.

    Args:
        records: Retrieved metadata dictionaries.

    Returns:
        Numbered string representation of the retrieved records.
    """
    blocks: list[str] = []
    for idx, record in enumerate(records, start=1):
        record_id = record.get("id", f"ROW-{idx}")
        chunk_text = record.get("text")
        if not chunk_text:
            category = record.get("category", "General")
            question = record.get("question", "")
            answer = record.get("answer", "")
            chunk_text = f"Category: {category}\nQuestion: {question}\nAnswer: {answer}"
        blocks.append(f"{idx}. [ID: {record_id}]\n{chunk_text}")
    return "\n\n".join(blocks)


def build_user_message(question: str, records: list[dict[str, Any]]) -> str:
    """Construct the exact user prompt containing only retrieved context and question."""
    formatted_context = format_context_records(records)
    return f"Context:\n{formatted_context}\n\nQuestion: {question}\n\nAnswer:"


def generate_grounded_answer(
    question: str,
    records: list[dict[str, Any]],
    model: str = DEFAULT_LLM_MODEL,
    api_key: str | None = None,
) -> tuple[str, str | None]:
    """Call Groq Chat Completions API with temperature=0 and strict context grounding.

    RAG Step 7: Grounded generation.
    Sends ONLY the system prompt, retrieved records, and current question to the LLM.
    Gracefully handles missing API keys, rate limits, and deprecated/invalid model names.

    Args:
        question: User's question.
        records: Retrieved records passing the similarity threshold.
        model: Groq model identifier.
        api_key: Optional runtime API key override (falls back to GROQ_API_KEY env var).

    Returns:
        Tuple of (response_text, error_message). On success, error_message is None.
        On error, response_text contains a user-friendly explanation and error_message
        records the error summary.
    """
    resolved_key = _resolve_api_key(api_key)

    if not resolved_key or resolved_key == "your_key_here":
        msg = (
            "GROQ_API_KEY is missing or still set to the placeholder value. "
            "Please add a valid key from https://console.groq.com to your .env file "
            "or enter one in the sidebar."
        )
        return f"API configuration error: {msg}", msg

    user_message = build_user_message(question, records)

    try:
        client = Groq(api_key=resolved_key)
        completion = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        content = (completion.choices[0].message.content or "").strip()
        if not content:
            return REFUSAL_MESSAGE, None
        return content, None

    except AuthenticationError:
        msg = (
            "Invalid GROQ_API_KEY. Please verify your API key at "
            "https://console.groq.com and update your .env file."
        )
        return f"Authentication error: {msg}", msg

    except RateLimitError:
        msg = (
            "Groq API rate limit reached. Please wait a few seconds and try again, "
            "or switch to another model in the sidebar."
        )
        return f"Rate limit error: {msg}", msg

    except (NotFoundError, BadRequestError) as exc:
        err_detail = str(exc)
        msg = (
            f"The selected model '{model}' failed ({err_detail}). "
            "Please check the Groq console (https://console.groq.com/docs/models) "
            "for current supported model names."
        )
        return f"Model error: {msg}", msg

    except (APIConnectionError, APITimeoutError) as exc:
        msg = f"Network error while contacting Groq API: {exc}"
        return f"Connection error: {msg}", msg

    except APIStatusError as exc:
        msg = (
            f"Groq API returned status {exc.status_code}: {exc.message}. "
            "If this is a model issue, please check the Groq console for current model names."
        )
        return f"API error: {msg}", msg

    except Exception as exc:
        msg = f"Unexpected error calling Groq API: {exc}"
        return f"Unexpected error: {msg}", msg
