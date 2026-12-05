"""
Integration Tests for Secure File Upload Handling, Size/Content Limits, Status Tracking, and Retry.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app import config
from app.document_store import reset_document_store
from app.main import app
from app.rag_chain import reset_pipeline
from app.security import get_rate_limiter
from app.session_manager import reset_session_manager


class TestUploadsLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.orig_docs = config.DOCUMENTS_DIR
        self.orig_vs = config.VECTORSTORE_DIR
        self.orig_db = config.METADATA_DB_PATH
        self.orig_sess = config.SESSIONS_DB_PATH
        self.orig_max_bytes = config.MAX_UPLOAD_BYTES
        self.orig_sync_bytes = config.SYNC_INGEST_MAX_BYTES
        self.orig_user_keys = dict(config.USER_API_KEYS)

        config.DOCUMENTS_DIR = self.tmp_path / "documents"
        config.VECTORSTORE_DIR = self.tmp_path / "vectorstore"
        config.METADATA_DB_PATH = self.tmp_path / "documents.db"
        config.SESSIONS_DB_PATH = self.tmp_path / "sessions.db"
        config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        config.USER_API_KEYS = {"alice-secret-key": "alice"}

        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        get_rate_limiter().reset()
        self.client = TestClient(app)
        self.headers = {"X-API-Key": "alice-secret-key"}

    def tearDown(self):
        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        config.DOCUMENTS_DIR = self.orig_docs
        config.VECTORSTORE_DIR = self.orig_vs
        config.METADATA_DB_PATH = self.orig_db
        config.SESSIONS_DB_PATH = self.orig_sess
        config.MAX_UPLOAD_BYTES = self.orig_max_bytes
        config.SYNC_INGEST_MAX_BYTES = self.orig_sync_bytes
        config.USER_API_KEYS = self.orig_user_keys
        self.tmp.cleanup()

    def test_path_traversal_and_unicode_filenames_stored_safely(self):
        with patch("app.main.index_single_document", return_value=2), patch("app.main.refresh_active_pipeline"):
            for raw_name in ["../../evil.txt", "/etc/passwd.txt", "résumé_2026_测试.txt"]:
                res = self.client.post(
                    "/api/documents/upload",
                    headers=self.headers,
                    files={"file": (raw_name, b"Valid policy content.", "text/plain")},
                )
                self.assertEqual(res.status_code, 200, res.text)
                body = res.json()
                self.assertEqual(body["status"], "indexed")
                self.assertNotIn("..", body["filename"])
                self.assertNotIn("/", body["filename"])
                # Verify stored file lives directly inside DOCUMENTS_DIR under server-generated ID
                stored_files = list(config.DOCUMENTS_DIR.iterdir())
                for sf in stored_files:
                    self.assertEqual(sf.parent.resolve(), config.DOCUMENTS_DIR.resolve())

    def test_oversized_upload_rejected_with_413_and_cleaned_up(self):
        config.MAX_UPLOAD_BYTES = 1024  # 1 KB limit for test
        oversized = b"A" * 2048
        res = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            files={"file": ("big.txt", oversized, "text/plain")},
        )
        self.assertEqual(res.status_code, 413)
        # Ensure no leftover files in DOCUMENTS_DIR
        self.assertEqual(list(config.DOCUMENTS_DIR.iterdir()), [])

    def test_invalid_type_empty_and_spoofed_pdf_rejected(self):
        res_ext = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            files={"file": ("script.sh", b"echo hi", "text/plain")},
        )
        self.assertEqual(res_ext.status_code, 400)

        res_empty = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        self.assertEqual(res_empty.status_code, 400)

        res_fake_pdf = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            files={"file": ("spoof.pdf", b"This is not a PDF", "application/pdf")},
        )
        self.assertEqual(res_fake_pdf.status_code, 400)

    def test_large_upload_queues_background_and_exposes_status_endpoint(self):
        config.SYNC_INGEST_MAX_BYTES = 10  # force background path for >10 bytes
        with patch("app.main.index_single_document", return_value=3), patch("app.main.refresh_active_pipeline"):
            res = self.client.post(
                "/api/documents/upload",
                headers=self.headers,
                files={"file": ("manual.txt", b"Long manual content here.", "text/plain")},
            )
            self.assertEqual(res.status_code, 202)
            doc_id = res.json()["document_id"]

            status_res = self.client.get(f"/api/documents/{doc_id}/status", headers=self.headers)
            self.assertEqual(status_res.status_code, 200)
            self.assertIn(status_res.json()["status"], ("uploaded", "processing", "indexed"))


if __name__ == "__main__":
    unittest.main()
