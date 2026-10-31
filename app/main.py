"""
FastAPI backend for GroundDoc-RAG.

Features:
- Administrative authentication for ingestion, document uploads, config changes, and vector store reset
- Constant-time validation with automatic bootstrap key protection
- Managed, expiring sessions with persistent SQLite storage
- Structured citations with page/chunk references and passage support verification
- Fixed evaluation dataset and hyperparameter grid-search benchmarking
"""
import logging
import os
import shutil
import uuid
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.citations import Citation
from app.evaluation import (
    evaluate_pipeline,
    load_evaluation_set,
    run_parameter_grid_search,
)
from app.ingestion import ingest as run_ingestion
from app.ingestion import reset_vectorstore, load_vectorstore
from app.rag_chain import get_pipeline, refresh_active_pipeline
from app.security import (
    require_admin_auth,
    require_client_auth,
    verify_admin_key,
)
from app.session_manager import get_session_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="GroundDoc-RAG: Advanced RAG System & Academic Dashboard",
    description="RAG-powered system with dynamic chunking, evaluations, reliable citations, and secure document management.",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    # Ensure persistent session manager is initialized
    session_mgr = get_session_manager()
    session_mgr.cleanup_expired_sessions()
    
    if config.is_bootstrap_admin_key():
        logger.warning(
            "[SECURITY ALERT] No ADMIN_API_KEY was set in environment. "
            "A persistent bootstrap administrative key was generated and stored in %s. "
            "All administrative endpoints are protected.",
            config.BASE_DIR / "data" / ".admin_key"
        )
    else:
        logger.info("[SECURITY] Administrative authentication initialized via configured environment key.")


# ---------- Schemas ----------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    session_id: Optional[str] = Field(
        None, description="Reuse to maintain conversation memory. Omit to start fresh."
    )


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    citations: List[Citation] = []
    session_id: str
    diagnostics: Optional[dict] = None


class IngestResponse(BaseModel):
    chunks_indexed: int
    message: str


class ResetResponse(BaseModel):
    status: str
    message: str


# ---------- Public & Diagnostic Endpoints ----------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "admin_auth_enforced": True,
        "is_bootstrap_admin": config.is_bootstrap_admin_key(),
    }


@app.get("/api/auth/status")
def auth_status(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    """Reports authentication mode and checks if the supplied key is an admin key."""
    is_admin = verify_admin_key(x_admin_key, x_api_key, authorization)
    return {
        "admin_auth_required": True,
        "client_auth_required": bool(config.API_KEY),
        "is_admin_authenticated": is_admin,
        "is_bootstrap_admin": config.is_bootstrap_admin_key(),
    }


@app.post("/api/auth/verify-admin")
def verify_admin(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    """Explicitly verifies administrative key validity."""
    if not verify_admin_key(x_admin_key, x_api_key, authorization):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrative key."
        )
    return {"status": "success", "message": "Administrative authentication successful."}


# ---------- Conversational Chat (Managed Expiring Sessions) ----------

@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    _auth: None = Depends(require_client_auth),
):
    """
    Ask a question. Uses managed, expiring sessions backed by persistent SQLite storage.
    Returns answer, source files, verified page/chunk citations, and diagnostics.
    """
    session_mgr = get_session_manager()
    session_id = request.session_id or str(uuid.uuid4())
    history = session_mgr.get_history(session_id)

    try:
        pipeline = get_pipeline()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    try:
        result = pipeline.ask(request.question, history=history)
    except Exception as e:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    # Persist the turn with expiration tracking
    session_mgr.append_turn(session_id, request.question, result["answer"])

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        citations=result.get("citations", []),
        session_id=session_id,
        diagnostics=result.get("diagnostics"),
    )


@app.delete("/chat/{session_id}")
def clear_session(
    session_id: str,
    _auth: None = Depends(require_client_auth),
):
    """Clears a managed conversation session."""
    session_mgr = get_session_manager()
    existed = session_mgr.clear_session(session_id)
    return {"cleared": existed, "session_id": session_id}


@app.get("/api/sessions/stats")
def session_stats():
    """Returns active session counts, message counts, and TTL configuration."""
    session_mgr = get_session_manager()
    return session_mgr.get_stats()


# ---------- Administrative Operations (Strict Authentication) ----------

@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(_admin: None = Depends(require_admin_auth)):
    """
    Re-scans documents, chunks, embeds, and rebuilds the vector store.
    Strictly protected by administrative authentication.
    """
    try:
        n_chunks = run_ingestion()
        refresh_active_pipeline()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    if n_chunks == 0:
        return IngestResponse(chunks_indexed=0, message="No supported documents found to index.")
    return IngestResponse(chunks_indexed=n_chunks, message="Vector store rebuilt successfully.")


@app.api_route("/api/reset", methods=["DELETE", "POST"], response_model=ResetResponse)
def reset_store(_admin: None = Depends(require_admin_auth)):
    """
    Clears all indexed vectors and resets the Chroma vector store.
    Strictly protected by administrative authentication.
    """
    try:
        reset_vectorstore()
        refresh_active_pipeline()
        return ResetResponse(
            status="success",
            message="Vector store and collection successfully cleared.",
        )
    except Exception as e:
        logger.exception("Reset failed")
        raise HTTPException(status_code=500, detail=f"Failed to reset vector store: {e}")


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    _admin: None = Depends(require_admin_auth),
):
    """
    Uploads a document to data/documents/.
    Strictly protected by administrative authentication.
    """
    allowed_exts = {".pdf", ".docx", ".txt", ".md"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format '{ext}'. Supported formats: PDF, DOCX, TXT, MD",
        )

    doc_dir = config.DOCUMENTS_DIR
    doc_dir.mkdir(parents=True, exist_ok=True)
    target_path = doc_dir / file.filename

    try:
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.exception("Failed to save uploaded file")
        raise HTTPException(status_code=500, detail=f"Failed to write file to disk: {e}")

    return {"filename": file.filename, "message": "Document uploaded successfully."}


@app.delete("/api/documents/{filename}")
def delete_document(
    filename: str,
    _admin: None = Depends(require_admin_auth),
):
    """
    Deletes a file from documents folder and clears its chunks.
    Strictly protected by administrative authentication.
    """
    target_path = config.DOCUMENTS_DIR / filename
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    try:
        os.remove(target_path)
    except Exception as e:
        logger.exception("Failed to delete file")
        raise HTTPException(status_code=500, detail=f"Failed to delete file from disk: {e}")

    try:
        db = load_vectorstore()
        db.delete(where={"source": filename})
        refresh_active_pipeline()
    except Exception as e:
        logger.warning("Could not delete vector db chunks for document %s: %s", filename, e)

    return {"filename": filename, "message": "Document deleted and index updated."}


@app.post("/api/config")
def update_sys_config(
    settings: dict,
    _admin: None = Depends(require_admin_auth),
):
    """
    Updates runtime settings dynamically.
    Strictly protected by administrative authentication.
    """
    try:
        config.save_dynamic_config(settings)
        return {"status": "success", "message": "Parameters updated successfully."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to update parameters: {e}")


# ---------- Document & Config Inspection ----------

@app.get("/api/documents")
def list_documents():
    """Lists files in data/documents/ with details and chunk counts."""
    doc_dir = config.DOCUMENTS_DIR
    if not doc_dir.exists():
        doc_dir.mkdir(parents=True, exist_ok=True)

    files = []
    chunk_counts = {}
    try:
        db = load_vectorstore()
        db_data = db.get()
        if db_data and "metadatas" in db_data and db_data["metadatas"]:
            for meta in db_data["metadatas"]:
                source = meta.get("source")
                if source:
                    chunk_counts[source] = chunk_counts.get(source, 0) + 1
    except Exception as e:
        logger.warning("Could not load chunk counts: %s", e)

    for entry in os.scandir(doc_dir):
        if entry.is_file() and not entry.name.startswith("."):
            stat = entry.stat()
            suffix = os.path.splitext(entry.name)[1].lower()
            files.append({
                "name": entry.name,
                "size_bytes": stat.st_size,
                "modified_at": stat.st_mtime,
                "chunks_count": chunk_counts.get(entry.name, 0),
                "extension": suffix,
            })
    return {"documents": sorted(files, key=lambda x: x["name"])}


@app.get("/api/config")
def get_sys_config():
    """Returns runtime settings."""
    return config._config_state


@app.get("/api/chunks")
def get_db_chunks(query: Optional[str] = None):
    """Fetches indexed chunks from the database for the Chunk Explorer."""
    try:
        db = load_vectorstore()
        db_data = db.get()
        chunks = []
        if db_data and "documents" in db_data and db_data["documents"]:
            for idx, text in enumerate(db_data["documents"]):
                metas = db_data["metadatas"][idx] if db_data["metadatas"] else {}
                source = metas.get("source", "unknown")
                page = metas.get("page", 1)
                chunk_id = metas.get("chunk_id", db_data["ids"][idx] if db_data["ids"] else str(idx))
                is_suspicious = metas.get("is_suspicious", False)

                if query and query.lower() not in text.lower() and query.lower() not in source.lower():
                    continue

                chunks.append({
                    "id": chunk_id,
                    "text": text,
                    "source": source,
                    "page": page,
                    "is_suspicious": is_suspicious,
                })
        return {"chunks": chunks}
    except Exception as e:
        logger.exception("Failed to get DB chunks")
        return {"chunks": [], "error": str(e)}


# ---------- Evaluation & Benchmarking APIs ----------

@app.get("/api/eval/set")
def get_evaluation_set():
    """Returns the fixed evaluation dataset."""
    try:
        items = load_evaluation_set()
        return {"items": items, "count": len(items)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load evaluation set: {e}")


@app.post("/api/eval/run")
def run_evaluation(top_k: Optional[int] = None):
    """
    Runs evaluation on the active RAG pipeline against the fixed evaluation dataset,
    measuring Retrieval Quality and Answer Quality independently.
    """
    try:
        pipeline = get_pipeline()
        summary = evaluate_pipeline(pipeline, top_k=top_k)
        return summary.model_dump()
    except Exception as e:
        logger.exception("Evaluation execution failed")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")


@app.get("/api/eval/benchmark")
def get_benchmark_results():
    """Returns the latest hyperparameter benchmark results."""
    if not config.BENCHMARK_RESULTS_PATH.exists():
        # If no benchmark run exists yet, run initial benchmark
        return {"status": "none", "message": "No previous benchmark recorded. Run POST /api/eval/benchmark."}
    try:
        with open(config.BENCHMARK_RESULTS_PATH, "r", encoding="utf-8") as f:
            import json
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read benchmark results: {e}")


@app.post("/api/eval/benchmark")
def trigger_hyperparameter_benchmark(
    _admin: None = Depends(require_admin_auth),
):
    """
    Executes hyperparameter grid-search across chunk size, overlap, embedding models,
    and Top-K settings using the fixed evaluation set.
    Strictly protected by administrative authentication.
    """
    try:
        results = run_parameter_grid_search(
            chunk_sizes=[250, 500, 1000],
            chunk_overlaps=[50, 100, 150],
            embedding_models=[
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2",
            ],
            top_ks=[2, 4, 6],
        )
        return results
    except Exception as e:
        logger.exception("Grid-search benchmark failed")
        raise HTTPException(status_code=500, detail=f"Benchmark execution failed: {e}")


# Serve UI at root URL. Mounted last so API endpoints are not shadowed.
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
