# GroundDoc-RAG — Intelligent Document Question Answering System

> A document-based Retrieval-Augmented Generation (RAG) platform that ingests multi-format documents with tenant isolation, hybrid dense + BM25 retrieval, provenance-verified citations, and reproducible evaluation benchmarks.

## 1. Overview

**Problem:** Academic RAG prototypes often leave API endpoints unauthenticated, mix users' documents and chat histories, break on re-ingestion or scanned PDFs, and report keyword overlap as validated faithfulness.

**Solution:** **GroundDoc-RAG** turns that prototype into a verifiable FastAPI + ChromaDB + Gemini document QA service with strict role/tenant isolation, safe streaming upload validation, idempotent per-document indexing, inverted-index BM25 + dense Reciprocal Rank Fusion (RRF), provenance-checked citations, and a reproducible 60-question retrieval benchmark.

---

## 2. Demo & Screenshots

![GroundDoc-RAG Chat Sandbox & Stage Diagnostics](docs/screenshots/dashboard_main.png)

### Local Demo Walkthrough
1. Start the server (`uvicorn app.main:app --port 8000`) and open `http://localhost:8000`.
2. Open **Engine Parameters** and enter your Administrative API key (from `ADMIN_API_KEY` or `data/.admin_key`).
3. Open **Document Hub**, upload a `.pdf`, `.docx`, `.txt`, or `.md` file, and observe its status transition (`uploaded` → `processing` → `indexed`).
4. In **Chat Sandbox**, ask a factual question grounded in your uploaded file and inspect the **verified citation cards** (filename, page, chunk ID, passage snippet) and stage-by-stage latency telemetry.
5. Ask an unanswerable question (e.g., dental insurance benefits when none exist in the corpus) and verify that the assistant abstains cleanly.

---

## 3. Features

*All features listed below are implemented and covered by automated unit and integration tests:*

- **Role-Based API Authentication & Rate Limiting:** Separates public, authenticated-user, and administrator-only routes; enforces non-empty secrets when `APP_ENV=production`; applies sliding-window rate limits on `/chat`, uploads, `/ingest`, and evaluation endpoints.
- **Strict Tenant Isolation:** Derives `tenant_id` from verified API keys (`USER_API_KEYS` / `APP_API_KEY` / `ADMIN_API_KEY`) and enforces ownership across SQLite chat sessions, document metadata records, ChromaDB vector queries (`filter={"tenant_id": ...}`), BM25 sparse search, and summarization.
- **Hardened File Uploads & Lifecycle Tracking:** Sanitizes display names, stores files under deterministic server-side IDs inside `DOCUMENTS_DIR`, enforces streaming byte limits (`413`), checks magic bytes / encrypted PDFs / DOCX ZIP structure / UTF-8 text, enforces per-user document & byte quotas, and tracks states (`uploaded`, `processing`, `indexed`, `failed`) with retry support.
- **Idempotent Re-Ingestion:** Replaces vectors per `document_id` with deterministic `chunk_id`s (`{document_id}:p{page}:c{idx}:{hash8}`), extracting new chunks before deleting old vectors so failed parses do not destroy the previous good index.
- **Hybrid Retrieval & Inverted-Index BM25:** Combines ChromaDB dense search with a cached inverted-index `SimpleBM25` (handling empty/zero-token corpora safely) via Reciprocal Rank Fusion (RRF) and optional keyword-reweighted reranking.
- **Hierarchical Summarization:** Groups all tenant-accessible chunks (never truncated to 10) into character-budgeted batches with map-reduce consolidation and explicit partial-coverage disclosure if batch caps are reached.
- **Query Routing Telemetry & Safe Fallbacks:** Uses deterministic fast-path rules plus a timeout-guarded LLM router validated strictly against `{"GENERAL", "SUMMARY", "RAG"}`, measuring routing, retrieval, reranking, and generation latencies separately.
- **Provenance-Verified Citations & Prompt Injection Defense:** Scans chunks for injection patterns, fences context in `<untrusted_document_context>` tags, redacts markdown exfiltration links, and validates that every citation belongs to a real retrieved chunk, matching `document_id`, and valid `page >= 1`.

---

## 4. Architecture

```mermaid
flowchart LR
    U["User / Admin Client"] -->|"API Key / Bearer"| API["FastAPI + Auth + Rate Limit"]
    API -->|"Upload + Magic-Byte Check"| Store["SQLite Metadata Store<br/>(uploaded -> processing -> indexed|failed)"]
    Store -->|"Extract + Deterministic Chunking"| Vec["ChromaDB (tenant_id filter)"]
    Store -->|"Corpus Version Sync"| BM25["Inverted-Index BM25 Cache"]

    API -->|"Chat Query + Session Check"| Sess["SQLite WAL Sessions<br/>(tenant_id + TTL)"]
    API --> Router["Fast-Path + Timeout-Guarded Router<br/>(GENERAL | SUMMARY | RAG)"]
    Router -->|"RAG / Hybrid"| RRF["Dense + BM25 -> RRF -> Rerank"]
    Vec --> RRF
    BM25 --> RRF
    Router -->|"SUMMARY"| MapRed["Batched Map-Reduce Summary"]
    RRF --> Fence["Untrusted Context Fencing"]
    MapRed --> Fence
    Fence --> LLM["Google Gemini Generation"]
    LLM --> Cite["Citation Provenance & Support Verifier"]
    Cite --> API
```

---

## 5. Tech Stack and Rationale

| Layer | Component | Rationale |
| --- | --- | --- |
| API & Security | FastAPI, Pydantic, custom sliding-window limiter | Typed request/response validation, OpenAPI schema source of truth, low overhead |
| Embeddings & Vector DB | `sentence-transformers/all-MiniLM-L6-v2`, ChromaDB | Local embeddings without external embedding billing; metadata filtering for tenant isolation |
| Keyword Retrieval | Custom inverted-index `SimpleBM25` + RRF | Zero extra infrastructure (no Redis/Elasticsearch required); exact-term recall on IDs/amounts |
| Generation | Google Gemini (`langchain-google-genai`) | Fast synthesis with configurable temperature, token caps, and strict request timeouts |
| Persistence | SQLite (WAL mode) for `sessions.db` & `documents.db` | Process-safe session TTL/LRU eviction and atomic document lifecycle state tracking |
| Quality & CI | `pytest`, `ruff`, `mypy`, GitHub Actions, Docker | Automated lint, type check, 52 unit/integration tests, and reproducible container build |

---

## 6. Setup

### Local Setup

```bash
git clone https://github.com/shivrajpawar514-commits/Rag-Chatbot.git
cd Rag-Chatbot
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Edit `.env` and set at minimum `GOOGLE_API_KEY` (and `ADMIN_API_KEY`, `APP_API_KEY` / `USER_API_KEYS`, and `CORS_ALLOW_ORIGINS` for production):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Key Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `development` | Set `production` to enforce explicit `ADMIN_API_KEY` and client/user keys at startup |
| `GOOGLE_API_KEY` | `""` | Google AI Studio key for Gemini synthesis |
| `ADMIN_API_KEY` | bootstrap file in dev | Required in production; protects `/ingest`, `/api/reset`, `/api/config`, `/api/chunks`, `/api/eval/benchmark` |
| `APP_API_KEY` / `USER_API_KEYS` | `""` | Shared client key or JSON/CSV map `{"token": "tenant_id"}` for multi-user isolation |
| `CORS_ALLOW_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated origin allowlist (never `*` in production) |
| `MAX_UPLOAD_BYTES` | `15728640` (15 MB) | Streaming upload byte cap |
| `SYNC_INGEST_MAX_BYTES` | `2097152` (2 MB) | Threshold above which uploads index asynchronously via `BackgroundTasks` |
| `RATE_LIMIT_CHAT_PER_MIN` | `30` | Per-caller chat requests/min |

### Docker Deployment

```bash
cp .env.example .env
# Set APP_ENV=production, GOOGLE_API_KEY, ADMIN_API_KEY, APP_API_KEY, CORS_ALLOW_ORIGINS in .env
docker compose up -d --build
```

The container runs as non-root user `appuser`, binds port `8000`, monitors `/health`, and persists `./data/documents`, `./data/vectorstore`, `./data/sessions.db`, and `./data/documents.db`.

### Backup & Restore Procedures

- **Backup:** Stop writes (or snapshot while idle) and archive the persistent data directory:
  ```bash
  tar -czf grounddoc_backup_$(date +%Y%m%d).tar.gz data/documents data/vectorstore data/sessions.db data/documents.db
  ```
- **Restore:** Stop the service, extract the archive into the project root, ensure `appuser` owns the files (`chown -R 1000:1000 data/` in Docker), and start the service.

### Running Tests & Checks

```bash
ruff check app tests scripts
mypy app
pytest -v
```

---

## 7. API Reference

All routes below are verified against FastAPI's `/openapi.json`. Requests to protected routes must include `X-API-Key`, `X-Admin-Key`, or `Authorization: Bearer <token>`.

| Method | Path | Auth Role | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Health check and operational request/timeout counters |
| `GET` | `/api/auth/status` | Public | Returns auth configuration flags and caller role |
| `POST` | `/api/auth/verify-admin` | Admin | Verifies administrative key validity |
| `POST` | `/chat` | User / Admin | Tenant-scoped Q&A with session history, verified citations, and stage latencies (`429` rate-limited) |
| `DELETE` | `/chat/{session_id}` | User / Admin | Deletes caller's session (`403` if owned by another tenant) |
| `GET` | `/api/sessions/stats` | Admin | System-wide session and message counts |
| `POST` | `/api/documents/upload` | User / Admin | Validates, saves, and indexes a file (`200` if `indexed`/`failed`, `202` if queued in background) |
| `POST` | `/api/documents/upload-batch` | User / Admin | Batch upload up to `MAX_FILES_PER_REQUEST` |
| `GET` | `/api/documents` | User / Admin | Lists documents owned by caller with indexing status and chunk counts |
| `GET` | `/api/documents/{document_id}/status` | User / Admin | Polls processing status (`uploaded` \| `processing` \| `indexed` \| `failed`) |
| `POST` | `/api/documents/{document_id}/retry` | User / Admin | Retries indexing for a failed/pending document |
| `DELETE` | `/api/documents/{document_ref}` | User / Admin | Deletes file, metadata record, and Chroma/BM25 entries (`403` cross-tenant) |
| `POST` | `/ingest` | Admin | Re-scans `DOCUMENTS_DIR` and synchronizes indexes idempotently |
| `DELETE` / `POST` | `/api/reset` | Admin | Resets Chroma vector store and marks tracked docs `uploaded` |
| `GET` / `POST` | `/api/config` | Admin | Reads or updates runtime hyperparameters |
| `GET` | `/api/chunks` | Admin | Inspects stored chunks in ChromaDB |
| `GET` | `/api/eval/set` | User / Admin | Returns the 60-item evaluation dataset |
| `POST` | `/api/eval/run` | User / Admin | Runs decoupled retrieval + answer evaluation (`429` rate-limited) |
| `GET` | `/api/eval/benchmark` | User / Admin | Returns saved grid-search benchmark results |
| `POST` | `/api/eval/benchmark` | Admin | Executes hyperparameter grid search (`429` rate-limited) |

### Error Codes
- `400`: Unsupported extension, invalid magic bytes, encrypted/empty/corrupted file, or invalid config
- `401`: Missing or invalid API key
- `403`: Valid user key attempting an admin-only route or cross-tenant resource access
- `404`: Document or resource not found
- `413`: Upload exceeds `MAX_UPLOAD_BYTES` or user storage quota
- `429`: Rate limit exceeded (returns `Retry-After` header)
- `500` / `504`: Internal or model-timeout failure (returns generic message with `request_id` correlation token)

### Verified `curl` Examples

```bash
# 1. Public health & auth status
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/api/auth/status

# 2. Upload and index a document (replace $API_KEY with your user or admin key)
curl -s -X POST http://127.0.0.1:8000/api/documents/upload \
  -H "X-API-Key: $API_KEY" \
  -F "file=@data/documents/sample_hr_policy.txt"

# 3. Check document indexing status
curl -s http://127.0.0.1:8000/api/documents/<document_id>/status \
  -H "X-API-Key: $API_KEY"

# 4. Ask a question
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question": "What is the home office stipend?"}'
```

---

## 8. Evaluation Results

Reproducible retrieval comparison executed with `python scripts/run_retrieval_benchmark.py` against `data/eval_corpus/` (5 policy documents, 11 chunks at `chunk_size=800`, `chunk_overlap=100`, `embedding_model=sentence-transformers/all-MiniLM-L6-v2`) and `data/evaluation_set.json` (60 manually reviewed questions: 50 retrievable queries + 10 unanswerable negative controls), evaluated at consistent `top_k=5`. Raw output is saved in [retrieval_comparison_report.json](data/retrieval_comparison_report.json).

| Method | Recall@5 | MRR | Precision@5 | p50 Latency | p95 Latency | Peak Traced Mem | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dense_only` | 1.0000 | 0.9767 | 0.4240 | 7.06 ms | 7.64 ms | 0.24 MB | Semantic vector similarity via ChromaDB |
| `bm25_only` | 1.0000 | 1.0000 | 0.3840 | 0.07 ms | 0.12 ms | 0.12 MB | Fastest; excels at exact dollar/numeric/policy terms |
| `hybrid_rrf` | 1.0000 | 1.0000 | 0.4080 | 7.63 ms | 7.98 ms | 0.26 MB | Combines dense + BM25; achieves MRR 1.0000 at ~7.6 ms |
| `hybrid_plus_reranker` | 1.0000 | 1.0000 | 0.4080 | 7.93 ms | 8.12 ms | 0.27 MB | Adds ~0.3 ms keyword reweighting overhead |

*Why Precision@5 is ~0.40:* At `chunk_size=800`, each policy document splits into 2–3 chunks; retrieving `top_k=5` across a 5-document corpus naturally pulls 2 relevant chunks plus 3 non-matching chunks (`2 / 5 = 0.40`). On larger corpora, `top_k` and chunk size trade off recall vs. precision.

### BM25 Inverted-Index Scaling (Measured)

| Corpus Size (chunks) | Index Build | p50 Query Latency | p95 Query Latency | Peak Traced Mem |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 1.26 ms | 0.13 ms | 0.17 ms | 0.04 MB |
| 1,000 | 19.46 ms | 1.16 ms | 1.54 ms | 1.11 MB |
| 5,000 | 95.92 ms | 5.97 ms | 7.77 ms | 5.48 MB |
| 10,000 | 196.86 ms | 12.26 ms | 15.73 ms | 10.96 MB |

---

## 9. Security

- **Authentication & Production Startup Guard:** All data, upload, evaluation, config, and chunk routes require verified credentials (`require_authenticated_user` / `require_admin_auth`). Starting with `APP_ENV=production` fails immediately if `ADMIN_API_KEY` or client/user keys are unset.
- **Tenant Isolation:** Session history, document listings, status/retry/delete endpoints, Chroma vector search, BM25 sparse search, and summarization all enforce `tenant_id` derived strictly from the authenticated API key—never from unverified client headers or session IDs.
- **Upload Defense-in-Depth:** Path-traversal protection (`resolve_safe_upload_path`), extension allowlist, streaming size enforcement (`413`), magic-byte/archive/UTF-8 content verification, encrypted-PDF rejection, extraction timeouts, and per-user quotas.
- **CORS, Rate Limiting & Error Redaction:** Explicit `CORS_ALLOW_ORIGINS` allowlist (no wildcard `*` in production), per-caller sliding-window rate limits (`429`), request correlation IDs (`X-Request-ID`), and generic 500 error responses so stack traces, file paths, and provider secrets are never exposed to clients.
- **Prompt Injection Defense:** Scans ingested chunks for override/role-spoofing patterns, isolates retrieved text inside `<untrusted_document_context>` envelopes, and redacts markdown image exfiltration payloads from LLM output.

---

## 10. Limitations and Roadmap

- **Scanned Image PDFs:** PDFs without an embedded text layer are explicitly detected and rejected (`failed` status) rather than indexed silently; integrating Tesseract/cloud OCR is a future enhancement.
- **Claim-Support Verifier:** Citation verification uses deterministic numeric/factual token alignment (`verify_passage_support`) and provenance checks rather than an NLI cross-encoder or LLM-as-a-judge (such as Ragas).
- **Single-Node Rate Limiter & Background Tasks:** Rate limiting and large-file background indexing currently run in-process; multi-replica horizontal scaling would move rate limits and ingestion queues to a shared store when justified by traffic.
- **Online End-to-End LLM Benchmark:** The retrieval comparison script runs deterministically offline; full end-to-end generation benchmarks (`POST /api/eval/run`) require a live `GOOGLE_API_KEY`.
