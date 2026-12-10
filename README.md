# Greenfield Institute of Technology — Grounded RAG FAQ Chatbot

A complete, modular **Retrieval-Augmented Generation (RAG)** chatbot built with Python, SentenceTransformers, FAISS, the Groq API, and Streamlit. The assistant answers questions **strictly** from a provided FAQ dataset (CSV or JSON) and refuses to answer when the requested information is not present in the dataset.

**Live Deployed App:** https://gurramjeevansurya-rag-chatbot-app-rkg8xn.streamlit.app/  
**GitHub Repository:** https://github.com/GURRAMJEEVANSURYA/rag-chatbot

---

## Project Overview

Standard LLMs rely on parametric training memory and can hallucinate institution-specific facts such as tuition fees, hostel curfews, or admission cutoffs. This project solves that problem using a two-layer grounded RAG pipeline:

1. **Semantic Retrieval (`all-MiniLM-L6-v2` + `faiss.IndexFlatIP`)**: Finds the most relevant FAQ records by cosine similarity.
2. **Threshold Gating + Strict LLM Prompting (Groq `openai/gpt-oss-20b`)**: Skips the LLM completely if no record meets the similarity threshold, and instructs the LLM to answer *only* from the retrieved records with `[Source: ID]` citations—or return `"I could not find this information in the provided dataset."`

---

## Architecture Diagram

```text
User Question
      │
      ▼
Embedding Model (sentence-transformers: all-MiniLM-L6-v2, L2-normalized)
      │
      ▼
Vector Database (FAISS IndexFlatIP — Cosine Similarity Search)
      │
      ├──► Max Similarity < Threshold (0.30) ──► Skip LLM ──► Exact Refusal Message
      │
      ▼ (Similarity >= Threshold)
Top-k Relevant Records (with IDs & scores)
      │
      ▼
LLM Prompt with Context (Groq API, temperature = 0, strict system prompt)
      │
      ▼
Grounded Answer + [Source: ID] Citations
      │
      ▼
Streamlit UI (Chat History, Expandable Sources, Sidebar Controls, Evaluation View)
```

---

## Key Features

- **Data Ingestion & Cleaning (`src/data_loader.py`)**: Supports both CSV and JSON datasets; strips whitespace, removes rows with missing questions/answers, deduplicates `(question, answer)` pairs, and reports a cleaning summary.
- **Generic Document Chunking (`src/document_builder.py`)**: Formats FAQ records cleanly (`Category / Question / Answer`) and falls back to `"column: value"` formatting for arbitrary uploaded datasets.
- **Persistent Vector Indexing (`src/vector_store.py`)**: Builds and caches a `faiss.IndexFlatIP` index inside `index/` and automatically rebuilds whenever the dataset SHA-256 hash changes.
- **Threshold-Gated Retrieval (`src/retriever.py`)**: Configurable `top-k` (1–10) and cosine similarity threshold (default `0.30`).
- **Strict Grounded Generation (`src/llm.py`)**: Uses Groq Chat Completions (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, and legacy options `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) with `temperature=0` and graceful error handling for missing keys, rate limits, or deprecated model names.
- **Interactive Streamlit UI (`app.py`)**: Chat interface with persistent session history, expandable source citations with similarity progress bars, custom CSV/JSON upload, dataset preview, and a built-in **Evaluation** view.
- **Automated Evaluation (`evaluate.py`)**: Evaluates 15 factual, paraphrased, and out-of-dataset questions and exports `evaluation_results.csv` and `TEST_REPORT.md`.

---

## How Grounding & Anti-Hallucination Work

1. **Zero Conversation Leakage to the LLM**: Only the current user question and the retrieved top-k dataset records are sent to Groq (`temperature=0`), preventing prior turns or external facts from influencing answers.
2. **Pre-LLM Similarity Cutoff**: If every retrieved record scores below the cosine similarity threshold (default `0.30`), the pipeline skips the API call and immediately returns `"I could not find this information in the provided dataset."`
3. **Mandatory Refusal & Citation Prompt**: Even when records pass the threshold (e.g., partial keyword overlap on an unsupported degree program), the system prompt forbids using general knowledge and requires `[Source: ID]` citations for every answer.

---

## Project Structure

```text
rag-chatbot/
├── data/
│   └── college_faq.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── document_builder.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── rag_pipeline.py
├── app.py
├── evaluate.py
├── tests/
│   └── test_questions.json
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── TEST_REPORT.md
```

---

## Setup Steps

> **Prerequisite:** Python 3.10 or higher.

### 1. Clone the Repository & Create a Virtual Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/GURRAMJEEVANSURYA/rag-chatbot.git
cd rag-chatbot
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/GURRAMJEEVANSURYA/rag-chatbot.git
cd rag-chatbot
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Get Your Free Groq API Key & Where to Paste It

> **Note:** For security, no API key is committed to this public repository. Follow the steps below to get a free key in under a minute and paste it into the app or `.env`.

#### Step A: Get a Free Groq API Key
1. Go to [console.groq.com/keys](https://console.groq.com/keys) and sign in (Google/GitHub sign-in works).
2. Click **Create API Key**, give it any name (e.g., `rag-chatbot`), and copy the key (`gsk_...`).

#### Step B: Choose Where to Paste the Key
- **Option 1 — Paste Directly in the Streamlit Sidebar (Fastest for testing):**
  Run `streamlit run app.py`, open the left sidebar under **RAG Configuration**, and paste your key into **`Groq API Key (optional if set in .env)`** (or use the key shared privately in the assignment submission):

  ![Where to paste Groq API Key in Sidebar](screenshots/api_key_sidebar.png)
- **Option 2 — Save in a `.env` File (Recommended for local use & `evaluate.py`):**
  **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
  **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```
  Open `.env` and paste your key:
  ```env
  GROQ_API_KEY=gsk_your_actual_groq_api_key
  ```
- **Option 3 — Streamlit Community Cloud Deployment:**
  In **App Settings → Secrets**, paste:
  ```toml
  GROQ_API_KEY = "gsk_your_actual_groq_api_key"
  ```

---

## How to Run

### Launch the Streamlit Web App

```bash
streamlit run app.py
```

### Run the Automated Evaluation Suite

```bash
python evaluate.py
```

This evaluates all 15 questions in `tests/test_questions.json`, writes detailed results to `evaluation_results.csv`, and generates `TEST_REPORT.md`.

### Run Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Sample Screenshots

### Chat Interface (Grounded Answer with Citation)
![Chat Interface](screenshots/chat.png)

### Expanded Sources & Similarity Scores
![Expanded Sources](screenshots/sources.png)

### Out-of-Dataset Refusal
![Out-of-Dataset Refusal](screenshots/refusal.png)

### Evaluation Dashboard
![Evaluation Dashboard](screenshots/evaluation.png)

---

## Limitations & Future Work

- **Single-Record Retrieval Scope**: Complex multi-part questions spanning several unrelated FAQ rows rely on `top-k` retrieving all needed records simultaneously.
- **No Hybrid Lexical Search**: Dense semantic search (`all-MiniLM-L6-v2`) can occasionally miss exact rare codes or phone extensions; adding BM25 + dense reciprocal rank fusion (RRF) would improve exact-match recall.
- **Multi-Turn Follow-Ups**: To guarantee strict grounding, each question is evaluated independently without passing chat history into retrieval; adding a query-rewriting step would allow safe pronoun resolution in follow-up questions.
- **PDF/Document Ingestion**: Extending `data_loader.py` with PDF and Markdown chunkers would support full student handbooks beyond tabular FAQs.
