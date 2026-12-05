"""
Integration Tests for API Auth Roles, Tenant Isolation, Rate Limiting, CORS, Error Redaction, and OpenAPI Smoke Checks.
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


class FakePipeline:
    def ask(self, question, history=None, tenant_id="default"):
        return {
            "answer": f"Answer for {tenant_id}",
            "sources": ["policy.txt"],
            "citations": [],
            "diagnostics": {
                "routing_latency_ms": 1,
                "retrieval_latency_ms": 2,
                "reranking_latency_ms": 0,
                "generation_latency_ms": 3,
                "total_latency_ms": 6,
                "retrieved_chunks": [],
            },
        }


class TestAPIAuthAndIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.orig_docs = config.DOCUMENTS_DIR
        self.orig_vs = config.VECTORSTORE_DIR
        self.orig_db = config.METADATA_DB_PATH
        self.orig_sess = config.SESSIONS_DB_PATH
        self.orig_user_keys = dict(config.USER_API_KEYS)
        self.orig_api_key = config.API_KEY

        config.DOCUMENTS_DIR = self.tmp_path / "documents"
        config.VECTORSTORE_DIR = self.tmp_path / "vectorstore"
        config.METADATA_DB_PATH = self.tmp_path / "documents.db"
        config.SESSIONS_DB_PATH = self.tmp_path / "sessions.db"
        config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        config.USER_API_KEYS = {
            "alice-token-123": "alice",
            "bob-token-456": "bob",
        }
        config.API_KEY = "shared-client-key"

        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        get_rate_limiter().reset()
        self.client = TestClient(app)
        self.admin_headers = {"X-Admin-Key": config.get_admin_key()}
        self.alice_headers = {"X-API-Key": "alice-token-123"}
        self.bob_headers = {"X-API-Key": "bob-token-456"}

    def tearDown(self):
        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        config.DOCUMENTS_DIR = self.orig_docs
        config.VECTORSTORE_DIR = self.orig_vs
        config.METADATA_DB_PATH = self.orig_db
        config.SESSIONS_DB_PATH = self.orig_sess
        config.USER_API_KEYS = self.orig_user_keys
        config.API_KEY = self.orig_api_key
        self.tmp.cleanup()

    def test_unauthenticated_requests_rejected_on_protected_routes(self):
        protected = [
            ("GET", "/api/chunks"),
            ("GET", "/api/config"),
            ("POST", "/api/config"),
            ("GET", "/api/documents"),
            ("GET", "/api/sessions/stats"),
            ("POST", "/api/eval/run"),
            ("POST", "/api/eval/benchmark"),
            ("POST", "/ingest"),
            ("DELETE", "/api/reset"),
            ("POST", "/chat"),
        ]
        for method, path in protected:
            res = self.client.request(method, path)
            self.assertEqual(res.status_code, 401, f"{method} {path} returned {res.status_code}")

    def test_normal_user_forbidden_from_admin_routes(self):
        admin_only = [
            ("GET", "/api/chunks"),
            ("GET", "/api/config"),
            ("GET", "/api/sessions/stats"),
            ("POST", "/api/eval/benchmark"),
            ("POST", "/ingest"),
            ("DELETE", "/api/reset"),
        ]
        for method, path in admin_only:
            res = self.client.request(method, path, headers=self.alice_headers)
            self.assertEqual(res.status_code, 403, f"{method} {path} returned {res.status_code}")

    def test_cross_user_document_and_session_isolation(self):
        # Alice uploads a document
        with patch("app.main.index_single_document", return_value=1), patch("app.main.refresh_active_pipeline"):
            up_res = self.client.post(
                "/api/documents/upload",
                headers=self.alice_headers,
                files={"file": ("alice_secret.txt", b"Secret Alice salary data.", "text/plain")},
            )
            self.assertEqual(up_res.status_code, 200)
            alice_doc_id = up_res.json()["document_id"]

        # Bob cannot see Alice's document in list, status, or delete
        bob_list = self.client.get("/api/documents", headers=self.bob_headers).json()["documents"]
        self.assertEqual(len(bob_list), 0)

        bob_status = self.client.get(f"/api/documents/{alice_doc_id}/status", headers=self.bob_headers)
        self.assertEqual(bob_status.status_code, 403)

        bob_del = self.client.delete(f"/api/documents/{alice_doc_id}", headers=self.bob_headers)
        self.assertEqual(bob_del.status_code, 403)

        # Alice creates a chat session; Bob cannot reuse or delete it
        with patch("app.main.get_pipeline", return_value=FakePipeline()):
            c1 = self.client.post(
                "/chat",
                headers=self.alice_headers,
                json={"question": "Hello", "session_id": "sess-alice-1"},
            )
            self.assertEqual(c1.status_code, 200)

            c_hijack = self.client.post(
                "/chat",
                headers=self.bob_headers,
                json={"question": "Steal history", "session_id": "sess-alice-1"},
            )
            self.assertEqual(c_hijack.status_code, 403)

            d_hijack = self.client.delete("/chat/sess-alice-1", headers=self.bob_headers)
            self.assertEqual(d_hijack.status_code, 403)

    def test_cors_rejects_untrusted_origin_allows_configured(self):
        ok_preflight = self.client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(ok_preflight.headers.get("access-control-allow-origin"), "http://localhost:8000")

        bad_preflight = self.client.options(
            "/chat",
            headers={
                "Origin": "https://evil-attacker.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(bad_preflight.headers.get("access-control-allow-origin"))

    def test_rate_limiting_returns_429(self):
        orig_limit = config.RATE_LIMIT_CHAT_PER_MIN
        config.RATE_LIMIT_CHAT_PER_MIN = 2
        get_rate_limiter().reset()
        try:
            with patch("app.main.get_pipeline", return_value=FakePipeline()):
                for _ in range(2):
                    r = self.client.post("/chat", headers=self.alice_headers, json={"question": "Hi"})
                    self.assertEqual(r.status_code, 200)
                r3 = self.client.post("/chat", headers=self.alice_headers, json={"question": "Hi again"})
                self.assertEqual(r3.status_code, 429)
                self.assertIn("Retry-After", r3.headers)
        finally:
            config.RATE_LIMIT_CHAT_PER_MIN = orig_limit
            get_rate_limiter().reset()

    def test_raw_exception_details_not_leaked_to_client(self):
        class BrokenPipeline:
            def ask(self, *args, **kwargs):
                raise ValueError("SECRET_INTERNAL_PATH=/Users/dev/.secret_key_xyz")

        with patch("app.main.get_pipeline", return_value=BrokenPipeline()):
            res = self.client.post("/chat", headers=self.alice_headers, json={"question": "Trigger error"})
            self.assertEqual(res.status_code, 500)
            body = res.json()
            self.assertNotIn("SECRET_INTERNAL_PATH", body["detail"])
            self.assertIn("ref:", body["detail"])
            self.assertIn("X-Request-ID", res.headers)

    def test_production_config_validation_fails_without_secrets(self):
        with patch.dict("os.environ", {"APP_ENV": "production", "ADMIN_API_KEY": "", "APP_API_KEY": "", "USER_API_KEYS": ""}):
            with self.assertRaises(RuntimeError):
                config.validate_production_config()

    def test_openapi_smoke_check_matches_documented_routes(self):
        schema = self.client.get("/openapi.json").json()
        paths = schema["paths"]
        expected = {
            "/health": "get",
            "/api/auth/status": "get",
            "/api/auth/verify-admin": "post",
            "/chat": "post",
            "/chat/{session_id}": "delete",
            "/api/sessions/stats": "get",
            "/api/documents/upload": "post",
            "/api/documents/upload-batch": "post",
            "/api/documents": "get",
            "/api/documents/{document_id}/status": "get",
            "/api/documents/{document_id}/retry": "post",
            "/api/documents/{document_ref}": "delete",
            "/ingest": "post",
            "/api/reset": "delete",
            "/api/config": "get",
            "/api/chunks": "get",
            "/api/eval/set": "get",
            "/api/eval/run": "post",
            "/api/eval/benchmark": "get",
        }
        for path, method in expected.items():
            self.assertIn(path, paths, f"Missing OpenAPI route: {path}")
            self.assertIn(method, paths[path], f"Missing method {method} on {path}")


if __name__ == "__main__":
    unittest.main()
