"""
Persistent SQLite Document & Ingestion Job Metadata Store.

Tracks:
- Stable, tenant-scoped document IDs and safe server-side filenames
- Content SHA-256 hashes for change detection
- Processing states: uploaded -> processing -> indexed | failed
- Per-tenant storage quotas and corpus version counter for BM25 cache invalidation
"""

import hashlib
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app import config

logger = logging.getLogger(__name__)

VALID_STATUSES = {"uploaded", "processing", "indexed", "failed"}


def compute_document_id(tenant_id: str, original_filename: str) -> str:
    """Compute a stable, deterministic document ID scoped to tenant and filename."""
    raw = f"{tenant_id}:{original_filename.strip().lower()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class DocumentStore:
    """Thread-safe SQLite metadata store for documents and ingestion states."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or config.METADATA_DB_PATH)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunks_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    indexed_at REAL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)
            conn.execute(
                "INSERT OR IGNORE INTO store_meta (key, value) VALUES ('corpus_version', '1')"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docs_tenant ON documents(tenant_id, original_filename);"
            )
            conn.commit()

    def get_corpus_version(self) -> int:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM store_meta WHERE key = 'corpus_version'"
            ).fetchone()
            return int(row["value"]) if row else 1

    def bump_corpus_version(self) -> int:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO store_meta (key, value) VALUES ('corpus_version', '2')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
                """
            )
            row = conn.execute(
                "SELECT value FROM store_meta WHERE key = 'corpus_version'"
            ).fetchone()
            conn.commit()
            return int(row["value"]) if row else 1

    def upsert_uploaded_document(
        self,
        tenant_id: str,
        original_filename: str,
        stored_filename: str,
        extension: str,
        size_bytes: int,
        content_hash: str,
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc_id = document_id or compute_document_id(tenant_id, original_filename)
        now = time.time()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, tenant_id, original_filename, stored_filename,
                    extension, size_bytes, content_hash, status, chunks_count,
                    error_message, created_at, updated_at, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', 0, '', ?, ?, NULL)
                ON CONFLICT(document_id) DO UPDATE SET
                    stored_filename = excluded.stored_filename,
                    extension = excluded.extension,
                    size_bytes = excluded.size_bytes,
                    content_hash = excluded.content_hash,
                    status = 'uploaded',
                    error_message = '',
                    updated_at = excluded.updated_at;
                """,
                (
                    doc_id,
                    tenant_id,
                    original_filename,
                    stored_filename,
                    extension,
                    size_bytes,
                    content_hash,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_document(doc_id, tenant_id=tenant_id)  # type: ignore[return-value]

    def set_status(
        self,
        document_id: str,
        status: str,
        chunks_count: Optional[int] = None,
        error_message: str = "",
        bump_version: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid document status: {status}")
        now = time.time()
        with self._get_connection() as conn:
            indexed_at = now if status == "indexed" else None
            if chunks_count is not None:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, chunks_count = ?, error_message = ?,
                        updated_at = ?, indexed_at = COALESCE(?, indexed_at)
                    WHERE document_id = ?
                    """,
                    (status, chunks_count, error_message, now, indexed_at, document_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, error_message = ?, updated_at = ?,
                        indexed_at = COALESCE(?, indexed_at)
                    WHERE document_id = ?
                    """,
                    (status, error_message, now, indexed_at, document_id),
                )
            if bump_version:
                conn.execute(
                    """
                    INSERT INTO store_meta (key, value) VALUES ('corpus_version', '2')
                    ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
                    """
                )
            conn.commit()
        return self.get_document(document_id)

    def get_document(
        self, document_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if not row:
                return None
            record = dict(row)
            if tenant_id is not None and record["tenant_id"] != tenant_id:
                raise PermissionError("Access denied: document belongs to another user.")
            return record

    def get_document_by_name(
        self, original_filename: str, tenant_id: str
    ) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE tenant_id = ? AND original_filename = ?",
                (tenant_id, original_filename),
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            if tenant_id is not None:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE tenant_id = ? ORDER BY original_filename ASC",
                    (tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY original_filename ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_user_usage(
        self, tenant_id: str, exclude_document_id: Optional[str] = None
    ) -> Tuple[int, int]:
        """Return (document_count, total_size_bytes) for quota checks."""
        with self._get_connection() as conn:
            if exclude_document_id:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes
                    FROM documents WHERE tenant_id = ? AND document_id != ?
                    """,
                    (tenant_id, exclude_document_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes
                    FROM documents WHERE tenant_id = ?
                    """,
                    (tenant_id,),
                ).fetchone()
            return int(row["cnt"]), int(row["total_bytes"])

    def delete_document(self, document_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        doc = self.get_document(document_id, tenant_id=tenant_id)
        if not doc:
            return None
        with self._get_connection() as conn:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            conn.execute(
                """
                INSERT INTO store_meta (key, value) VALUES ('corpus_version', '2')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
                """
            )
            conn.commit()
        return doc


_document_store_instance: Optional[DocumentStore] = None


def get_document_store() -> DocumentStore:
    global _document_store_instance
    if _document_store_instance is None:
        _document_store_instance = DocumentStore()
    return _document_store_instance


def reset_document_store() -> None:
    global _document_store_instance
    _document_store_instance = None
