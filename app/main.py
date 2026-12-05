"""
FastAPI backend for GroundDoc-RAG.

Features:
- Role-based API authentication (public, authenticated-user, administrator-only)
- Strict tenant isolation on sessions, documents, vector search, and BM25 search
- Environment-based CORS allowlist and startup secret enforcement in production
- Safe upload handling: sanitized display names, UUID/hash storage paths, streaming size limits,
  magic-byte/content validation, per-user quotas, and upload-to-ingestion status tracking
- Sliding-window rate limiting on chat, upload, and evaluation endpoints
- Request correlation IDs, structured logging, and generic client error responses
"""

import hashlib
import json
import logging
import os
import re
import time
import uuid
from typing import Dict, List, Optional

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.citations import Citation
from app.document_store import compute_document_id, get_document_store
from app.evaluation import (
    evaluate_pipeline,
    load_evaluation_set,
    run_parameter_grid_search,
)
from app.ingestion import (
    DocumentValidationError,
    ScannedOrEmptyDocumentError,
    delete_document_vectors,
    index_single_document,
    ingest as run_ingestion,
    reset_vectorstore,
    resolve_safe_upload_path,
    sanitize_display_filename,
    sync_disk_documents_to_store,
    validate_extension,
    validate_file_signature_and_content,
)
from app.rag_chain import get_pipeline, refresh_active_pipeline
from app.security import (
    AuthContext,
    rate_limit,
    require_admin_auth,
    require_authenticated_user,
    require_client_auth,
    resolve_auth_context,
)
from app.session_manager import get_session_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_OPS_METRICS: Dict[str, int] = {
    "total_requests": 0,
    "failed_requests": 0,
    "timeout_errors": 0,
}

app = FastAPI(
    title="GroundDoc-RAG: Document Question Answering System",
    description="RAG system with hybrid retrieval, tenant isolation, provenance-verified citations, and evaluation.",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get_cors_allow_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Admin-Key"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "")
    req_id = (
        incoming_id
        if re.fullmatch(r"[a-zA-Z0-9_-]{4,64}", incoming_id)
        else uuid.uuid4().hex[:12]
    )
    request.state.request_id = req_id
    _OPS_METRICS["total_requests"] += 1
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        _OPS_METRICS["failed_requests"] += 1
        logger.exception(
            "Unhandled server exception",
            extra={"event": "unhandled_exception", "request_id": req_id, "path": request.url.path},
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )
    if response.status_code >= 500:
        _OPS_METRICS["failed_requests"] += 1
    duration_ms = int((time.perf_counter() - t0) * 1000)
    response.headers["X-Request-ID"] = req_id
    logger.info(
        "HTTP %s %s -> %d (%dms) req_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        req_id,
    )
    return response


@app.on_event("startup")
def startup_event():
    config.validate_production_config()
    session_mgr = get_session_manager()
    session_mgr.cleanup_expired_sessions()
    sync_disk_documents_to_store(config.DOCUMENTS_DIR, tenant_id="default")

    if config.is_bootstrap_admin_key():
        logger.warning(
            "Development bootstrap admin key initialized at %s.",
            config.BASE_DIR / "data" / ".admin_key",
        )
    else:
        logger.info("Administrative authentication initialized from environment configuration.")


# ---------- Schemas ----------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="The user's question.")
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


def _req_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def _background_ingest_task(document_id: str, tenant_id: str) -> None:
    try:
        index_single_document(document_id, tenant_id=tenant_id)
        refresh_active_pipeline()
    except Exception:
        logger.warning(
            "Background ingestion failed",
            extra={"event": "background_ingest_failed", "document_id": document_id},
        )


async def _process_single_upload(
    file: UploadFile,
    auth: AuthContext,
    background_tasks: BackgroundTasks,
) -> Dict[str, object]:
    display_name = sanitize_display_filename(file.filename)
    ext = validate_extension(display_name)
    document_id = compute_document_id(auth.tenant_id, display_name)

    store = get_document_store()
    doc_count, total_bytes = store.get_user_usage(auth.tenant_id, exclude_document_id=document_id)
    if doc_count >= config.MAX_USER_DOCUMENTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document quota exceeded (max {config.MAX_USER_DOCUMENTS} documents per user).",
        )

    doc_dir = config.DOCUMENTS_DIR
    doc_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{document_id}{ext}"
    temp_filename = f"{document_id}_{uuid.uuid4().hex[:8]}{ext}.tmp"
    temp_path = resolve_safe_upload_path(doc_dir, temp_filename)
    target_path = resolve_safe_upload_path(doc_dir, stored_filename)

    size_bytes = 0
    hasher = hashlib.sha256()
    try:
        with temp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed upload size ({config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                if total_bytes + size_bytes > config.MAX_USER_STORAGE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Per-user storage quota exceeded.",
                    )
                hasher.update(chunk)
                out.write(chunk)

        if size_bytes == 0:
            raise DocumentValidationError("Uploaded file is empty.")

        validate_file_signature_and_content(temp_path, ext)
        os.replace(temp_path, target_path)
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except DocumentValidationError as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception:
        temp_path.unlink(missing_ok=True)
        logger.exception("Failed writing uploaded file", extra={"event": "upload_write_failed"})
        raise HTTPException(status_code=500, detail="Document upload failed.")

    content_hash = hasher.hexdigest()
    store.upsert_uploaded_document(
        tenant_id=auth.tenant_id,
        original_filename=display_name,
        stored_filename=stored_filename,
        extension=ext,
        size_bytes=size_bytes,
        content_hash=content_hash,
        document_id=document_id,
    )

    if size_bytes <= config.SYNC_INGEST_MAX_BYTES:
        try:
            chunks_indexed = index_single_document(document_id, tenant_id=auth.tenant_id)
            refresh_active_pipeline()
            return {
                "document_id": document_id,
                "filename": display_name,
                "status": "indexed",
                "chunks_indexed": chunks_indexed,
                "status_url": f"/api/documents/{document_id}/status",
                "message": "Document uploaded and indexed successfully.",
            }
        except (DocumentValidationError, ScannedOrEmptyDocumentError, TimeoutError) as e:
            return {
                "document_id": document_id,
                "filename": display_name,
                "status": "failed",
                "chunks_indexed": 0,
                "status_url": f"/api/documents/{document_id}/status",
                "message": str(e),
            }
        except Exception:
            return {
                "document_id": document_id,
                "filename": display_name,
                "status": "failed",
                "chunks_indexed": 0,
                "status_url": f"/api/documents/{document_id}/status",
                "message": "Document indexing failed. Retry or inspect document content.",
            }

    background_tasks.add_task(_background_ingest_task, document_id, auth.tenant_id)
    return {
        "document_id": document_id,
        "filename": display_name,
        "status": "uploaded",
        "chunks_indexed": 0,
        "status_url": f"/api/documents/{document_id}/status",
        "message": "Document uploaded and queued for background indexing.",
    }


# ---------- Public & Auth Status Endpoints ----------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "environment": config.APP_ENV,
        "admin_auth_enforced": True,
        "ops": dict(_OPS_METRICS),
    }


@app.get("/api/auth/status")
def auth_status(
    x_admin_key: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    """Report authentication requirements and caller role."""
    auth = resolve_auth_context(x_admin_key, x_api_key, authorization, None)
    return {
        "admin_auth_required": True,
        "client_auth_required": bool(config.API_KEY or config.USER_API_KEYS or config.IS_PRODUCTION),
        "is_authenticated": auth is not None,
        "is_admin_authenticated": bool(auth and auth.is_admin),
        "role": auth.role if auth else "anonymous",
    }


@app.post("/api/auth/verify-admin")
def verify_admin(auth: AuthContext = Depends(require_admin_auth)):
    """Verify administrative key validity."""
    return {"status": "success", "role": auth.role, "message": "Administrative authentication successful."}


# ---------- Conversational Chat (Tenant-Isolated Expiring Sessions) ----------

@app.post("/chat", response_model=ChatResponse)
def chat(
    request_body: ChatRequest,
    request: Request,
    auth: AuthContext = Depends(require_client_auth),
    _rl: None = Depends(rate_limit("chat", lambda: config.RATE_LIMIT_CHAT_PER_MIN)),
):
    """
    Ask a question scoped strictly to the authenticated caller's tenant and session ownership.
    """
    req_id = _req_id(request)
    session_mgr = get_session_manager()
    session_id = request_body.session_id or str(uuid.uuid4())

    try:
        history = session_mgr.get_history(session_id, tenant_id=auth.tenant_id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to session.")

    try:
        pipeline = get_pipeline()
    except RuntimeError as e:
        logger.error("Pipeline initialization error req_id=%s", req_id)
        if "GOOGLE_API_KEY" in str(e):
            raise HTTPException(
                status_code=503,
                detail="GOOGLE_API_KEY is not configured. Add it to .env and restart the server.",
            )
        raise HTTPException(status_code=500, detail=f"Service configuration error (ref: {req_id}).")

    try:
        result = pipeline.ask(request_body.question, history=history, tenant_id=auth.tenant_id)
    except TimeoutError:
        _OPS_METRICS["timeout_errors"] += 1
        logger.warning("Chat model timeout req_id=%s", req_id)
        raise HTTPException(status_code=504, detail=f"Model request timed out (ref: {req_id}).")
    except Exception:
        logger.exception("Chat request failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to generate answer (ref: {req_id}).")

    try:
        session_mgr.append_turn(
            session_id,
            request_body.question,
            result["answer"],
            tenant_id=auth.tenant_id,
        )
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to session.")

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
    auth: AuthContext = Depends(require_client_auth),
):
    """Clear a managed conversation session if owned by the caller."""
    session_mgr = get_session_manager()
    try:
        existed = session_mgr.clear_session(session_id, tenant_id=auth.tenant_id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to session.")
    return {"cleared": existed, "session_id": session_id}


@app.get("/api/sessions/stats")
def session_stats(_admin: AuthContext = Depends(require_admin_auth)):
    """Return system-wide active session counts, message counts, and TTL configuration."""
    return get_session_manager().get_stats()


# ---------- Document Lifecycle Endpoints (Authenticated User / Tenant-Scoped) ----------

@app.post("/api/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    auth: AuthContext = Depends(require_authenticated_user),
    _rl: None = Depends(rate_limit("upload", lambda: config.RATE_LIMIT_UPLOAD_PER_MIN)),
):
    """
    Upload, validate, and automatically index a single document for the authenticated user.
    Small files index synchronously; larger files queue in background and expose /status.
    """
    try:
        result = await _process_single_upload(file, auth, background_tasks)
    except DocumentValidationError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    if result["status"] == "uploaded":
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=result)
    return result


@app.post("/api/documents/upload-batch")
async def upload_documents_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    auth: AuthContext = Depends(require_authenticated_user),
    _rl: None = Depends(rate_limit("upload", lambda: config.RATE_LIMIT_UPLOAD_PER_MIN)),
):
    """Upload multiple documents up to MAX_FILES_PER_REQUEST."""
    if len(files) > config.MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many files in one request (max {config.MAX_FILES_PER_REQUEST}).",
        )
    results = []
    for f in files:
        try:
            results.append(await _process_single_upload(f, auth, background_tasks))
        except DocumentValidationError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return {"results": results}


@app.get("/api/documents")
def list_documents(auth: AuthContext = Depends(require_authenticated_user)):
    """List documents owned by the authenticated user with indexing status and chunk counts."""
    sync_disk_documents_to_store(config.DOCUMENTS_DIR, tenant_id="default")
    store = get_document_store()
    records = store.list_documents(tenant_id=auth.tenant_id)
    documents = [
        {
            "document_id": r["document_id"],
            "name": r["original_filename"],
            "extension": r["extension"],
            "size_bytes": r["size_bytes"],
            "modified_at": r["updated_at"],
            "indexed_at": r["indexed_at"],
            "chunks_count": r["chunks_count"],
            "status": r["status"],
            "error_message": r["error_message"],
        }
        for r in records
    ]
    return {"documents": documents}


@app.get("/api/documents/{document_id}/status")
def get_document_status(
    document_id: str,
    auth: AuthContext = Depends(require_authenticated_user),
):
    """Inspect processing/indexing status for a specific document owned by the caller."""
    store = get_document_store()
    try:
        record = store.get_document(document_id, tenant_id=auth.tenant_id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to document.")
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {
        "document_id": record["document_id"],
        "filename": record["original_filename"],
        "status": record["status"],
        "chunks_indexed": record["chunks_count"],
        "error_message": record["error_message"],
        "updated_at": record["updated_at"],
        "indexed_at": record["indexed_at"],
    }


@app.post("/api/documents/{document_id}/retry")
def retry_document_ingestion(
    document_id: str,
    request: Request,
    auth: AuthContext = Depends(require_authenticated_user),
    _rl: None = Depends(rate_limit("upload", lambda: config.RATE_LIMIT_UPLOAD_PER_MIN)),
):
    """Retry indexing for a failed or pending document owned by the caller."""
    req_id = _req_id(request)
    store = get_document_store()
    try:
        record = store.get_document(document_id, tenant_id=auth.tenant_id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to document.")
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    try:
        chunks = index_single_document(document_id, tenant_id=auth.tenant_id)
        refresh_active_pipeline()
        return {
            "document_id": document_id,
            "filename": record["original_filename"],
            "status": "indexed",
            "chunks_indexed": chunks,
        }
    except (DocumentValidationError, ScannedOrEmptyDocumentError, TimeoutError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception:
        logger.exception("Retry ingestion failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Document processing failed (ref: {req_id}).")


@app.delete("/api/documents/{document_ref}")
def delete_document(
    document_ref: str,
    request: Request,
    auth: AuthContext = Depends(require_authenticated_user),
):
    """
    Delete a document (by document_id or display filename) owned by the caller,
    removing both its disk file and all associated vector/BM25 index entries.
    """
    req_id = _req_id(request)
    store = get_document_store()

    try:
        record = store.get_document(document_ref, tenant_id=auth.tenant_id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to document.")

    if not record:
        try:
            safe_name = sanitize_display_filename(document_ref)
            record = store.get_document_by_name(safe_name, tenant_id=auth.tenant_id)
        except DocumentValidationError:
            record = None

    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    try:
        file_path = resolve_safe_upload_path(config.DOCUMENTS_DIR, record["stored_filename"])
        if file_path.exists():
            file_path.unlink()
    except Exception:
        logger.exception("Failed deleting document file req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to delete document (ref: {req_id}).")

    delete_document_vectors(record["document_id"])
    store.delete_document(record["document_id"], tenant_id=auth.tenant_id)
    refresh_active_pipeline()

    return {
        "document_id": record["document_id"],
        "filename": record["original_filename"],
        "message": "Document deleted and index synchronized.",
    }


# ---------- Administrative Endpoints ----------

@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(
    request: Request,
    auth: AuthContext = Depends(require_admin_auth),
    _rl: None = Depends(rate_limit("upload", lambda: config.RATE_LIMIT_UPLOAD_PER_MIN)),
):
    """Re-scan documents, chunk, embed, and synchronize vector and BM25 indexes."""
    req_id = _req_id(request)
    try:
        n_chunks = run_ingestion(tenant_id=auth.tenant_id)
        refresh_active_pipeline()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Documents directory not found.")
    except Exception:
        logger.exception("Ingestion failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Ingestion failed (ref: {req_id}).")

    if n_chunks == 0:
        return IngestResponse(chunks_indexed=0, message="No supported documents found to index.")
    return IngestResponse(chunks_indexed=n_chunks, message="Vector store rebuilt successfully.")


@app.delete("/api/reset", response_model=ResetResponse)
@app.post("/api/reset", response_model=ResetResponse, operation_id="reset_store_post")
def reset_store(
    request: Request,
    _admin: AuthContext = Depends(require_admin_auth),
):
    """Clear all indexed vectors and reset the Chroma vector store."""
    req_id = _req_id(request)
    try:
        reset_vectorstore()
        refresh_active_pipeline()
        return ResetResponse(
            status="success",
            message="Vector store and collection successfully cleared.",
        )
    except Exception:
        logger.exception("Reset failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to reset vector store (ref: {req_id}).")


@app.get("/api/config")
def get_sys_config(_admin: AuthContext = Depends(require_admin_auth)):
    """Return runtime settings (administrator-only)."""
    return config._config_state


@app.post("/api/config")
def update_sys_config(
    settings: dict,
    request: Request,
    _admin: AuthContext = Depends(require_admin_auth),
):
    """Update runtime settings dynamically (administrator-only)."""
    req_id = _req_id(request)
    try:
        config.save_dynamic_config(settings)
        return {"status": "success", "message": "Parameters updated successfully."}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid parameter value.")
    except Exception:
        logger.exception("Config update failed req_id=%s", req_id)
        raise HTTPException(status_code=400, detail=f"Failed to update parameters (ref: {req_id}).")


@app.get("/api/chunks")
def get_db_chunks(
    request: Request,
    query: Optional[str] = None,
    _admin: AuthContext = Depends(require_admin_auth),
):
    """Fetch indexed chunks from ChromaDB for administrative inspection."""
    req_id = _req_id(request)
    try:
        pipeline = get_pipeline() if config.GOOGLE_API_KEY else None
        db = pipeline.vectorstore if pipeline else None
        if db is None:
            from app.ingestion import load_vectorstore
            db = load_vectorstore()
        db_data = db.get()
        chunks = []
        if db_data and "documents" in db_data and db_data["documents"]:
            metas_list = db_data.get("metadatas") or []
            ids_list = db_data.get("ids") or []
            for idx, text in enumerate(db_data["documents"]):
                metas = metas_list[idx] if idx < len(metas_list) and metas_list[idx] else {}
                source = metas.get("source", "unknown")
                page = metas.get("page", 1)
                tenant_id = metas.get("tenant_id", "default")
                document_id = metas.get("document_id")
                chunk_id = metas.get("chunk_id", ids_list[idx] if idx < len(ids_list) else str(idx))
                is_suspicious = metas.get("is_suspicious", False)

                if query and query.lower() not in text.lower() and query.lower() not in source.lower():
                    continue

                chunks.append({
                    "id": chunk_id,
                    "document_id": document_id,
                    "tenant_id": tenant_id,
                    "text": text,
                    "source": source,
                    "page": page,
                    "is_suspicious": is_suspicious,
                })
        return {"chunks": chunks}
    except Exception:
        logger.exception("Failed to get DB chunks req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to inspect chunks (ref: {req_id}).")


# ---------- Evaluation & Benchmarking APIs ----------

@app.get("/api/eval/set")
def get_evaluation_set(
    request: Request,
    _auth: AuthContext = Depends(require_authenticated_user),
):
    """Return the fixed evaluation dataset."""
    req_id = _req_id(request)
    try:
        items = load_evaluation_set()
        return {"items": items, "count": len(items)}
    except Exception:
        logger.exception("Failed to load evaluation set req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to load evaluation set (ref: {req_id}).")


@app.post("/api/eval/run")
def run_evaluation(
    request: Request,
    top_k: Optional[int] = None,
    auth: AuthContext = Depends(require_authenticated_user),
    _rl: None = Depends(rate_limit("eval", lambda: config.RATE_LIMIT_EVAL_PER_MIN)),
):
    """Run evaluation on the active RAG pipeline against the fixed evaluation dataset."""
    req_id = _req_id(request)
    try:
        pipeline = get_pipeline()
        summary = evaluate_pipeline(pipeline, top_k=top_k, tenant_id=auth.tenant_id)
        return summary.model_dump()
    except Exception:
        logger.exception("Evaluation execution failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Evaluation failed (ref: {req_id}).")


@app.get("/api/eval/benchmark")
def get_benchmark_results(
    request: Request,
    _auth: AuthContext = Depends(require_authenticated_user),
):
    """Return the latest hyperparameter benchmark results."""
    req_id = _req_id(request)
    if not config.BENCHMARK_RESULTS_PATH.exists():
        return {"status": "none", "message": "No previous benchmark recorded. Run POST /api/eval/benchmark."}
    try:
        with open(config.BENCHMARK_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.exception("Failed reading benchmark results req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Failed to read benchmark results (ref: {req_id}).")


@app.post("/api/eval/benchmark")
def trigger_hyperparameter_benchmark(
    request: Request,
    _admin: AuthContext = Depends(require_admin_auth),
    _rl: None = Depends(rate_limit("eval", lambda: config.RATE_LIMIT_EVAL_PER_MIN)),
):
    """Execute hyperparameter grid-search across chunk size, overlap, and Top-K."""
    req_id = _req_id(request)
    try:
        return run_parameter_grid_search(
            chunk_sizes=[300, 600, 1000],
            chunk_overlaps=[50, 100, 150],
            embedding_models=["bm25-inverted-index"],
            top_ks=[2, 4, 6],
        )
    except Exception:
        logger.exception("Grid-search benchmark failed req_id=%s", req_id)
        raise HTTPException(status_code=500, detail=f"Benchmark execution failed (ref: {req_id}).")


# Serve UI at root URL. Mounted last so API endpoints are not shadowed.
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
