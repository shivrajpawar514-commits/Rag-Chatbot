from __future__ import annotations

"""
Ingestion pipeline: validate -> extract -> chunk with deterministic IDs -> embed -> idempotently persist to Chroma.

Features:
- Safe filename sanitization and path-traversal protection
- Magic-byte / MIME / content validation (PDF encryption/scanned check, DOCX zip check, UTF-8 text check)
- Extraction timeout and page/character limits
- Deterministic chunk IDs and idempotent per-document replacement (no duplicate/stale chunks)
- Document status lifecycle tracking: uploaded -> processing -> indexed | failed
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple
import zipfile

try:
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import (
        PyPDFLoader,
        Docx2txtLoader,
        TextLoader,
        UnstructuredMarkdownLoader,
    )
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False

    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: Dict[str, Any] = field(default_factory=dict)

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import docx2txt
    HAS_DOCX2TXT = True
except ImportError:
    HAS_DOCX2TXT = False

from app import config
from app.document_store import compute_document_id, get_document_store
from app.security import scan_for_prompt_injection

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

LOADER_MAP = {}
if HAS_LANGCHAIN:
    LOADER_MAP = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
    }


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails safety, type, or content checks."""


class ScannedOrEmptyDocumentError(ValueError):
    """Raised when a document contains no extractable text (e.g., scanned PDF)."""


def sanitize_display_filename(raw_filename: Optional[str]) -> str:
    """
    Extract a safe display filename from user input, stripping any POSIX/Windows path
    components, null bytes, and control characters.
    """
    if not raw_filename or not isinstance(raw_filename, str):
        raise DocumentValidationError("Filename is required.")
    if "\x00" in raw_filename:
        raise DocumentValidationError("Invalid filename.")

    # Handle both Windows and POSIX separators regardless of host OS
    name = PureWindowsPath(raw_filename).name
    name = PurePosixPath(name).name
    # Strip control characters and leading dots/whitespace
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name in {".", ".."}:
        raise DocumentValidationError("Invalid filename.")
    if len(name) > 200:
        stem = Path(name).stem[:180]
        suffix = Path(name).suffix[:20]
        name = f"{stem}{suffix}"
    return name


def validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file type '{ext or 'none'}'. Supported formats: PDF, DOCX, TXT, MD."
        )
    return ext


def resolve_safe_upload_path(base_dir: Path, stored_filename: str) -> Path:
    """Resolve a server-generated filename inside base_dir and verify no path escape."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / stored_filename).resolve()
    if base_resolved not in target.parents:
        raise DocumentValidationError("Invalid storage path.")
    return target


def validate_file_signature_and_content(file_path: Path, ext: str) -> None:
    """
    Validate file magic bytes, encryption state, page counts, and encoding.
    Raises DocumentValidationError with an actionable message on failure.
    """
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise DocumentValidationError("Uploaded file is empty.")

    with file_path.open("rb") as f:
        header = f.read(16)

    if ext == ".pdf":
        if not header.startswith(b"%PDF-"):
            raise DocumentValidationError("Invalid PDF signature: file is not a valid PDF.")
        if HAS_PYPDF:
            try:
                reader = PdfReader(str(file_path))
                if reader.is_encrypted:
                    raise DocumentValidationError(
                        "Encrypted or password-protected PDFs are not supported."
                    )
                num_pages = len(reader.pages)
                if num_pages == 0:
                    raise DocumentValidationError("PDF has zero pages.")
                if num_pages > config.MAX_DOCUMENT_PAGES:
                    raise DocumentValidationError(
                        f"PDF exceeds maximum allowed page limit ({config.MAX_DOCUMENT_PAGES} pages)."
                    )
            except DocumentValidationError:
                raise
            except Exception:
                raise DocumentValidationError("Corrupted or unreadable PDF file.")

    elif ext == ".docx":
        if not header.startswith(b"PK\x03\x04") or not zipfile.is_zipfile(file_path):
            raise DocumentValidationError("Invalid DOCX signature: file is not a valid DOCX archive.")
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    raise DocumentValidationError("Invalid DOCX structure: missing word/document.xml.")
        except DocumentValidationError:
            raise
        except Exception:
            raise DocumentValidationError("Corrupted or unreadable DOCX archive.")

    elif ext in {".txt", ".md"}:
        sample = file_path.read_bytes()[:65536]
        if b"\x00" in sample:
            raise DocumentValidationError("Binary content is not allowed in text/markdown files.")
        try:
            file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise DocumentValidationError("Text/Markdown file must be valid UTF-8 encoded text.")


def _extract_pages_sync(file_path: Path, ext: str, display_name: str, document_id: str, tenant_id: str) -> List[Document]:
    """Extract raw page/section Documents from a validated file on disk."""
    docs: List[Document] = []

    if ext == ".pdf":
        if HAS_PYPDF:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                raise DocumentValidationError("Encrypted PDFs are not supported.")
            if len(reader.pages) > config.MAX_DOCUMENT_PAGES:
                raise DocumentValidationError(
                    f"PDF exceeds maximum allowed page limit ({config.MAX_DOCUMENT_PAGES} pages)."
                )
            for idx, page_obj in enumerate(reader.pages, start=1):
                text = (page_obj.extract_text() or "").strip()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": display_name,
                                "document_id": document_id,
                                "tenant_id": tenant_id,
                                "page": idx,
                            },
                        )
                    )
        elif HAS_LANGCHAIN:
            loaded = PyPDFLoader(str(file_path)).load()
            for d in loaded:
                page_num = int(d.metadata.get("page", 0)) + 1 if "page" in d.metadata else 1
                if d.page_content.strip():
                    docs.append(
                        Document(
                            page_content=d.page_content,
                            metadata={
                                "source": display_name,
                                "document_id": document_id,
                                "tenant_id": tenant_id,
                                "page": page_num,
                            },
                        )
                    )
        if not docs or sum(len(d.page_content.strip()) for d in docs) == 0:
            raise ScannedOrEmptyDocumentError(
                "No extractable text found in PDF (file may be empty or a scanned image PDF requiring OCR)."
            )

    elif ext == ".docx":
        text = ""
        if HAS_DOCX2TXT:
            text = (docx2txt.process(str(file_path)) or "").strip()
        elif HAS_LANGCHAIN:
            loaded = Docx2txtLoader(str(file_path)).load()
            text = "\n\n".join(d.page_content for d in loaded if d.page_content).strip()
        if not text:
            raise ScannedOrEmptyDocumentError("No extractable text found in DOCX document.")
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": display_name,
                    "document_id": document_id,
                    "tenant_id": tenant_id,
                    "page": 1,
                },
            )
        )

    elif ext in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ScannedOrEmptyDocumentError("Document contains no readable text.")
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": display_name,
                    "document_id": document_id,
                    "tenant_id": tenant_id,
                    "page": 1,
                },
            )
        )

    total_chars = sum(len(d.page_content) for d in docs)
    if total_chars > config.MAX_DOCUMENT_CHARS:
        raise DocumentValidationError(
            f"Extracted document text ({total_chars} chars) exceeds limit ({config.MAX_DOCUMENT_CHARS} chars)."
        )

    return docs


def extract_document_with_timeout(
    file_path: Path,
    ext: str,
    display_name: str,
    document_id: str,
    tenant_id: str,
    timeout_seconds: Optional[float] = None,
) -> List[Document]:
    """Extract document pages with a strict timeout guard."""
    timeout = timeout_seconds or config.EXTRACTION_TIMEOUT_SECONDS
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_extract_pages_sync, file_path, ext, display_name, document_id, tenant_id)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            raise TimeoutError(f"Document extraction timed out after {timeout:.1f}s.")


def _fallback_split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Deterministic text splitter used when langchain_text_splitters is unavailable."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - chunk_overlap)
    pieces = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        pieces.append(text[start:end])
        if end == len(text):
            break
        start += step
    return pieces


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks and attach deterministic provenance metadata."""
    chunk_size = int(config._config_state.get("chunk_size", config.CHUNK_SIZE))
    chunk_overlap = int(config._config_state.get("chunk_overlap", config.CHUNK_OVERLAP))
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 5)

    if HAS_LANGCHAIN:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)
    else:
        chunks = []
        for doc in docs:
            for part in _fallback_split_text(doc.page_content, chunk_size, chunk_overlap):
                chunks.append(Document(page_content=part, metadata=dict(doc.metadata)))

    # Track per-(document_id, page) offsets & deterministic IDs
    cursor_by_doc_page: Dict[Tuple[str, int], int] = {}
    for idx, c in enumerate(chunks):
        source = c.metadata.get("source", "unknown")
        tenant_id = c.metadata.get("tenant_id", "default")
        document_id = c.metadata.get("document_id") or compute_document_id(tenant_id, source)
        page = int(c.metadata.get("page", 1) or 1)
        content_hash = hashlib.sha256(c.page_content.encode("utf-8")).hexdigest()[:12]
        chunk_id = f"{document_id}:p{page}:c{idx}:{content_hash[:8]}"

        page_cursor_key = (document_id, page)
        char_start = cursor_by_doc_page.get(page_cursor_key, 0)
        char_end = char_start + len(c.page_content)
        cursor_by_doc_page[page_cursor_key] = char_start + max(1, len(c.page_content) - chunk_overlap)

        c.metadata["document_id"] = document_id
        c.metadata["tenant_id"] = tenant_id
        c.metadata["source"] = source
        c.metadata["page"] = page
        c.metadata["chunk_index"] = idx
        c.metadata["chunk_id"] = chunk_id
        c.metadata["content_hash"] = content_hash
        c.metadata["char_start"] = char_start
        c.metadata["char_end"] = char_end

        injection_scan = scan_for_prompt_injection(c.page_content)
        c.metadata["is_suspicious"] = injection_scan["is_injection"]
        c.metadata["injection_risk"] = injection_scan["risk_score"]

    logger.info(
        "Chunked documents",
        extra={"event": "chunk_documents", "docs": len(docs), "chunks": len(chunks)},
    )
    return chunks


_embedding_instance = None


def get_embedding_function() -> HuggingFaceEmbeddings:
    global _embedding_instance
    if _embedding_instance is None:
        logger.info("Loading HuggingFaceEmbeddings model: %s", config.EMBEDDING_MODEL)
        _embedding_instance = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embedding_instance


def load_vectorstore() -> Chroma:
    """Load or initialize the persistent Chroma vector store."""
    embeddings = get_embedding_function()
    config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.VECTORSTORE_DIR),
    )


def delete_document_vectors(document_id: str, vectorstore: Optional[Any] = None) -> None:
    """Delete all vectors belonging to a specific document_id."""
    db = vectorstore or load_vectorstore()
    try:
        db.delete(where={"document_id": document_id})
    except Exception as e:
        logger.warning("Failed deleting vectors for document_id=%s: %s", document_id, e)


def upsert_document_chunks(chunks: List[Document], document_id: str, vectorstore: Optional[Any] = None) -> int:
    """
    Idempotently replace all vectors for document_id with the provided chunks.
    Chunks are prepared before deletion so extraction failures never delete existing vectors.
    """
    if not chunks:
        return 0
    db = vectorstore or load_vectorstore()
    delete_document_vectors(document_id, vectorstore=db)
    ids = [str(c.metadata["chunk_id"]) for c in chunks]
    db.add_documents(documents=chunks, ids=ids)
    return len(chunks)


def index_single_document(
    document_id: str,
    tenant_id: str = "default",
    vectorstore: Optional[Any] = None,
) -> int:
    """
    Execute extract -> chunk -> embed -> upsert for a tracked document record.
    Updates status transitions: processing -> indexed | failed.
    """
    store = get_document_store()
    record = store.get_document(document_id, tenant_id=tenant_id)
    if not record:
        raise FileNotFoundError(f"Document '{document_id}' not found.")

    file_path = resolve_safe_upload_path(config.DOCUMENTS_DIR, record["stored_filename"])
    if not file_path.exists():
        store.set_status(document_id, "failed", error_message="Stored document file missing from disk.")
        raise FileNotFoundError("Stored document file missing from disk.")

    store.set_status(document_id, "processing", error_message="")
    try:
        validate_file_signature_and_content(file_path, record["extension"])
        docs = extract_document_with_timeout(
            file_path=file_path,
            ext=record["extension"],
            display_name=record["original_filename"],
            document_id=document_id,
            tenant_id=tenant_id,
        )
        chunks = chunk_documents(docs)
        if not chunks:
            raise ScannedOrEmptyDocumentError("Document yielded zero indexable chunks.")

        n_chunks = upsert_document_chunks(chunks, document_id=document_id, vectorstore=vectorstore)
        store.set_status(document_id, "indexed", chunks_count=n_chunks, error_message="", bump_version=True)
        return n_chunks
    except Exception as e:
        safe_msg = str(e) if isinstance(
            e, (DocumentValidationError, ScannedOrEmptyDocumentError, TimeoutError)
        ) else "Document processing failed."
        store.set_status(document_id, "failed", error_message=safe_msg)
        logger.exception("Document indexing failed", extra={"event": "index_failed", "document_id": document_id})
        raise


def load_documents(source_dir: Path, tenant_id: str = "default") -> List[Document]:
    """Load every supported file under source_dir into Document objects with provenance."""
    docs: List[Document] = []
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {source_dir}")

    files = sorted(
        f for f in source_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS and not f.name.startswith(".")
    )
    for path in files:
        ext = path.suffix.lower()
        doc_id = compute_document_id(tenant_id, path.name)
        try:
            validate_file_signature_and_content(path, ext)
            loaded = _extract_pages_sync(path, ext, path.name, doc_id, tenant_id)
            docs.extend(loaded)
        except Exception as e:
            logger.error("Failed to load %s: %s", path.name, e)
    return docs


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """Embed chunks with deterministic IDs and persist to Chroma."""
    db = load_vectorstore()
    if chunks:
        by_doc: Dict[str, List[Document]] = {}
        for c in chunks:
            doc_id = c.metadata["document_id"]
            by_doc.setdefault(doc_id, []).append(c)
        for doc_id, doc_chunks in by_doc.items():
            upsert_document_chunks(doc_chunks, document_id=doc_id, vectorstore=db)
    logger.info("Persisted %d chunks to vector store at %s", len(chunks), config.VECTORSTORE_DIR)
    return db


def reset_vectorstore() -> bool:
    """Safely reset the vector store and bump corpus version."""
    try:
        if config.VECTORSTORE_DIR.exists():
            shutil.rmtree(config.VECTORSTORE_DIR)
        config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
        store = get_document_store()
        for doc in store.list_documents():
            store.set_status(doc["document_id"], "uploaded", chunks_count=0, error_message="")
        store.bump_corpus_version()
        logger.info("Vector store directory reset at %s", config.VECTORSTORE_DIR)
        return True
    except Exception as e:
        logger.error("Failed to reset vector store: %s", e)
        raise


def sync_disk_documents_to_store(source_dir: Optional[Path] = None, tenant_id: str = "default") -> List[Dict[str, Any]]:
    """
    Register any untracked files in source_dir (such as bundled sample docs) into DocumentStore.
    """
    source_dir = Path(source_dir or config.DOCUMENTS_DIR)
    source_dir.mkdir(parents=True, exist_ok=True)
    store = get_document_store()

    existing_records = {r["stored_filename"]: r for r in store.list_documents()}
    synced: List[Dict[str, Any]] = []

    for path in sorted(source_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue
        if path.name in existing_records:
            synced.append(existing_records[path.name])
            continue

        # Legacy or pre-bundled file (e.g., sample_hr_policy.txt)
        content_bytes = path.read_bytes()
        content_hash = hashlib.sha256(content_bytes).hexdigest()
        doc_id = compute_document_id(tenant_id, path.name)
        rec = store.upsert_uploaded_document(
            tenant_id=tenant_id,
            original_filename=path.name,
            stored_filename=path.name,
            extension=ext,
            size_bytes=len(content_bytes),
            content_hash=content_hash,
            document_id=doc_id,
        )
        synced.append(rec)

    return synced


def ingest(source_dir: Optional[Path] = None, tenant_id: str = "default", vectorstore: Optional[Any] = None) -> int:
    """
    Full idempotent pipeline: sync untracked disk docs -> extract -> chunk -> upsert per document_id.
    Returns total chunks indexed.
    """
    source_dir = Path(source_dir or config.DOCUMENTS_DIR)
    if not source_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {source_dir}")

    sync_disk_documents_to_store(source_dir, tenant_id=tenant_id)
    store = get_document_store()
    records = store.list_documents(tenant_id=tenant_id)

    total_chunks = 0
    for rec in records:
        try:
            total_chunks += index_single_document(
                rec["document_id"], tenant_id=rec["tenant_id"], vectorstore=vectorstore
            )
        except Exception as e:
            logger.warning("Skipping failed document %s during ingest: %s", rec["original_filename"], e)
    return total_chunks


if __name__ == "__main__":
    n = ingest()
    print(f"Ingestion complete. {n} chunks indexed into '{config.COLLECTION_NAME}'.")
