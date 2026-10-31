# ⚡ GroundDoc-RAG: Advanced Retrieval-Augmented Generation System & Dashboard

<div align="center">

![Python Version](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![CI Status](https://img.shields.io/badge/CI-Passing-10B981?style=for-the-badge&logo=github-actions&logoColor=white)

**An enterprise-grade, academically verifiable Retrieval-Augmented Generation (RAG) platform and Academic Project Dashboard for question-answering over unstructured documents. Features decoupled retrieval vs. answer evaluation, passage support verification, indirect prompt injection defense, administrative authentication, and persistent expiring sessions.**

</div>

---

## 🌟 Key Highlights & Core Capabilities

- **Decoupled Evaluation Benchmark (`data/evaluation_set.json`)**:
  - Measures **Retrieval Quality** independently from **Answer Quality**.
  - **Retrieval Metrics**: Hit Rate@K, Mean Reciprocal Rank (MRR), Precision@K, Recall@K, Keyword Coverage, and Retrieval Latency.
  - **Answer Metrics**: Token-level F1, Groundedness/Faithfulness, Citation Verification Rate, and Negative Control Abstention Accuracy.
- **Reliable Citations with Passage Support Verification**:
  - Every answer includes structured citations with source filenames, 1-indexed page numbers, and unique chunk IDs (`{filename}:p{page}:c{idx}`).
  - An algorithmic passage support verifier cross-validates claimed facts against cited text chunks, assigning verification confidence scores and human-readable rationales.
- **Hyperparameter Grid-Search & Benchmarking**:
  - Test and compare permutations of **Chunk Size** (e.g. 250, 500, 1000), **Overlap** (e.g. 50, 100, 150), **Embedding Models** (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`), and **Top-K** settings using the fixed evaluation dataset.
  - Generates a competitive leaderboard ranking configurations by retrieval quality and latency tradeoffs.
- **Prompt Injection Defense & Untrusted Content Fencing**:
  - Proactively scans uploaded documents for indirect prompt injection attacks, role-spoofing markers (`<|im_start|>`, `[INST]`), and markdown exfiltration payloads.
  - Encloses all retrieved text within explicit `<untrusted_document_context>` isolation envelopes.
  - Hardened system prompt instructs LLM to treat retrieved documents strictly as passive, untrusted data.
- **Administrative Authentication with Automatic Bootstrap Protection**:
  - Enforces constant-time administrative authentication for ingestion (`/ingest`), document uploads (`/api/documents/upload`), document deletions (`/api/documents/{filename}`), configuration updates (`/api/config`), and vector-store reset operations (`/api/reset`).
  - **Zero-Unprotected-Endpoints Guarantee**: If no `ADMIN_API_KEY` is provided in `.env`, a secure, cryptographically random bootstrap admin key is automatically generated and stored in `data/.admin_key` with strict `0600` permissions. Administrative operations are never exposed unprotected.
- **Managed, Expiring Sessions with Persistent SQLite Storage**:
  - Replaces unbounded in-memory dictionaries with a thread-safe, multi-process SQLite backend (`data/sessions.db`) operating in WAL (Write-Ahead Logging) mode.
  - Automatic sliding-window turn history, TTL inactivity expiration (`SESSION_TTL_SECONDS`), and LRU capacity pruning (`MAX_ACTIVE_SESSIONS`).
- **Cognitive Query Routing & Hybrid Retrieval**:
  - Routes queries dynamically across `GENERAL`, `SUMMARY`, and `RAG` modes.
  - Hybrid search merges dense vector similarity with sparse BM25 lexical ranking via Reciprocal Rank Fusion (RRF):
    $$\text{RRF\_Score}(d) = \sum_{m \in M} \frac{1}{60 + \text{Rank}_m(d)}$$

---

## 🏗️ System Architecture

```
                                  [ User Document Uploads ]
                                  (PDF, DOCX, TXT, MD files)
                                              │
                                              ▼
                             [ Prompt Injection Security Scanner ]
                             (Neutralizes ChatML & Exfil Attacks)
                                              │
                                              ▼
                                 [ Recursive Text Splitter ]
                              (Metadata: Source, Page, Chunk ID)
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    ▼                                                   ▼
         [ Dense Embedding Model ]                             [ Sparse BM25 Index ]
        (sentence-transformers)                               (Lexical Query Match)
                    │                                                   │
                    ▼                                                   ▼
        [ ChromaDB Vector Store ]                             [ In-Memory Keyword Map ]
                    │                                                   │
                    └─────────────────────────┬─────────────────────────┘
                                              ▼
                                  [ Reciprocal Rank Fusion ]
                                    (Top-K Ranked Chunks)
                                              │
                                              ▼
                            [ Untrusted Data Boundary Isolation ]
                           (<untrusted_document_context> envelopes)
                                              │
                                              ▼
                                  [ LLM Answer Synthesis ]
                                    (Google Gemini API)
                                              │
                                              ▼
                           [ Citation Passage Support Verifier ]
                          (Fact Verification & Support Rationale)
                                              │
                                              ▼
                          [ Persistent Expiring SQLite Session ]
                               (WAL Mode / TTL Expiration)
```

---

## 🚀 Quickstart Guide

### 1. Clone & Setup
```bash
git clone https://github.com/shivrajpawar514-commits/Rag-Chatbot.git
cd Rag-Chatbot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env and configure your Google AI Studio API key:
# GOOGLE_API_KEY="your_api_key_here"
# Optional: Set a custom ADMIN_API_KEY (if left blank, a bootstrap key is generated at data/.admin_key)
# ADMIN_API_KEY="your_admin_secret_key"
```

### 3. Run Application
```bash
uvicorn app.main:app --reload --port 8000
```
Open **http://localhost:8000** in your browser.

---

## 🧪 Running Automated Tests

GroundDoc-RAG features an extensive unit and integration test suite covering configuration, decoupled evaluations, citation verification, prompt injection defense, and SQLite session lifecycles:

```bash
python -m unittest discover tests
```

---

## 📡 API Reference

### Conversational & Public Endpoints
- `GET /` — Interactive Web Dashboard
- `GET /health` — Service health and security status
- `POST /chat` — Conversational query with persistent session memory, verified citations, and telemetry
- `DELETE /chat/{session_id}` — Explicitly clear a managed conversation session
- `GET /api/sessions/stats` — Retrieve session store statistics (active, expired, message totals)
- `GET /api/documents` — Catalog of indexed documents and chunk statistics
- `GET /api/chunks` — Query raw stored vector chunks in ChromaDB
- `GET /api/config` — View active hyperparameters and runtime configuration
- `GET /api/eval/set` — Retrieve the fixed benchmark evaluation dataset
- `POST /api/eval/run` — Execute evaluation benchmark on current pipeline (retrieval vs. answer metrics)
- `GET /api/eval/benchmark` — Fetch saved hyperparameter grid-search leaderboard

### Administrative Endpoints *(Requires `X-Admin-Key` or `Authorization: Bearer <key>`)*
- `POST /api/auth/verify-admin` — Verify validity of administrative key
- `POST /ingest` — Trigger full document scan, chunking, and vector index synchronization
- `POST /api/documents/upload` — Upload new documents (PDF, DOCX, TXT, MD)
- `DELETE /api/documents/{filename}` — Delete document and prune its vector chunks
- `POST /api/config` — Update engine hyperparameters and prompt templates dynamically
- `DELETE /api/reset` — Completely wipe and re-initialize the vector store index
- `POST /api/eval/benchmark` — Execute multi-parameter grid-search across chunk sizes, overlaps, models, and Top-K

---

## 📜 License
MIT License. Free for educational, research, and commercial use.
