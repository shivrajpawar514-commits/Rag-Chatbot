# ⚡ GroundDoc-RAG: Advanced Retrieval-Augmented Generation System & Dashboard

<div align="center">

![Python Version](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![CI Status](https://img.shields.io/badge/CI-Passing-10B981?style=for-the-badge&logo=github-actions&logoColor=white)

**An advanced, production-grade Retrieval-Augmented Generation (RAG) platform and Academic Project Dashboard for question-answering over unstructured documents. Built with FastAPI, LangChain, Google Gemini, ChromaDB, and Sentence-Transformers.**

</div>

---

## 🌟 Key Highlights & Advanced Features

- **Cognitive Query Routing**: Uses LLM classification to automatically route queries to `GENERAL` (direct response, 0ms retrieval latency), `SUMMARY` (multi-document synthesis), or `RAG` (targeted vector/keyword search).
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF)**: Merges dense semantic embeddings (`all-MiniLM-L6-v2`) with sparse lexical matching (zero-dependency BM25) using standard RRF formulas:
  $$\text{RRF\_Score}(d) = \sum_{m \in M} \frac{1}{60 + \text{Rank}_m(d)}$$
- **Multi-Query Expansion**: Dynamically expands queries into 3 alternative formulations to maximize semantic coverage and recall across document indexes.
- **Keyword-Reweighted Reranking**: Boosts chunk relevance scores dynamically based on exact query term frequency and overlap.
- **Interactive Academic Dashboard (`/`)**:
  - **Chat Sandbox & RAG Debugger**: Live chat interface alongside a real-time diagnostics console displaying query latency splits (retrieval vs. synthesis), exact prompt payloads, retrieved chunk weights, and **RAG Triad** evaluation scores (Context Relevance, Groundedness, Answer Relevance).
  - **Document Hub**: Drag-and-drop file uploader (PDF, DOCX, TXT, MD) with multi-stage index synchronization.
  - **Vector Chunk Inspector**: Direct queryable viewer to inspect text chunk partitions stored inside ChromaDB.
  - **Engine Hyperparameters**: Live sliders and controls for Temperature, Top-K, Chunk Size, Overlap, Retrieval Mode, and System Prompt templates.
  - **Project Metadata & Architecture**: Editable academic credentials with interactive Mermaid.js system architecture flowcharts.

---

## 🏗️ System Architecture

```
                                  [ User Document Uploads ]
                                  (PDF, DOCX, TXT, MD files)
                                              │
                                              ▼
                                 [ Recursive Text Splitter ]
                                   (Chunk Size & Overlap)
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
                                   [ Context Assembler ]
                                              │
                                              ▼
                                  [ LLM Answer Synthesis ]
                                    (Google Gemini API)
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
# Add your Gemini API key in .env:
# GOOGLE_API_KEY="your_api_key_here"
```

### 3. Run Application
```bash
uvicorn app.main:app --reload --port 8000
```
Open **http://localhost:8000** in your browser.

---

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t grounddoc-rag .

# Run container
docker run -p 8000:8000 --env-file .env grounddoc-rag
```

---

## 🧪 Running Unit Tests

```bash
python -m unittest discover tests
```

---

## 📡 API Reference

- `GET /` — Interactive Web Dashboard
- `POST /api/chat` — Query processing with RAG pipeline and real-time telemetry
- `GET /api/config` — Fetch current engine hyperparameters
- `POST /api/config` — Update temperature, chunking, Top-K, and prompt settings
- `POST /api/upload` — Ingest new PDF, DOCX, TXT, or MD documents
- `GET /api/chunks` — Inspect stored vector chunks in ChromaDB
- `DELETE /api/reset` — Clear vector store index

---

## 📜 License
MIT License. Free for educational and commercial use.
