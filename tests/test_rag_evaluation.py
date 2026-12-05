"""
End-to-End Integration Tests: Upload -> Ingest -> Retrieve -> Answer -> Citation & Evaluation.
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
from app.evaluation import evaluate_pipeline, load_evaluation_set
from app.main import app
from app.rag_chain import RAGPipeline, reset_pipeline
from app.security import get_rate_limiter
from app.session_manager import reset_session_manager


class TestEndToEndRagAndEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.orig_docs = config.DOCUMENTS_DIR
        self.orig_vs = config.VECTORSTORE_DIR
        self.orig_db = config.METADATA_DB_PATH
        self.orig_sess = config.SESSIONS_DB_PATH
        self.orig_user_keys = dict(config.USER_API_KEYS)

        config.DOCUMENTS_DIR = self.tmp_path / "documents"
        config.VECTORSTORE_DIR = self.tmp_path / "vectorstore"
        config.METADATA_DB_PATH = self.tmp_path / "documents.db"
        config.SESSIONS_DB_PATH = self.tmp_path / "sessions.db"
        config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        config.USER_API_KEYS = {"alice-key": "alice"}

        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        get_rate_limiter().reset()
        self.client = TestClient(app)
        self.headers = {"X-API-Key": "alice-key"}

    def tearDown(self):
        reset_document_store()
        reset_session_manager()
        reset_pipeline()
        config.DOCUMENTS_DIR = self.orig_docs
        config.VECTORSTORE_DIR = self.orig_vs
        config.METADATA_DB_PATH = self.orig_db
        config.SESSIONS_DB_PATH = self.orig_sess
        config.USER_API_KEYS = self.orig_user_keys
        self.tmp.cleanup()

    def test_evaluation_dataset_has_50_plus_items_and_negative_controls(self):
        items = load_evaluation_set()
        self.assertGreaterEqual(len(items), 50)
        abstain_items = [i for i in items if i.get("expected_abstain") is True]
        self.assertGreaterEqual(len(abstain_items), 10)

    def test_upload_ingest_retrieve_answer_citation_flow(self):
        from tests.test_ingestion import FakeVectorStore

        mem_vs = FakeVectorStore()

        def fake_sim_search(query, k=4, filter=None):
            res = []
            for cid, rec in mem_vs.records.items():
                if filter and not all(rec["metadata"].get(fk) == fv for fk, fv in filter.items()):
                    continue
                from app.ingestion import Document
                res.append((Document(page_content=rec["document"], metadata=rec["metadata"]), 0.15))
            return res[:k]

        mem_vs.similarity_search_with_score = fake_sim_search

        with patch("app.ingestion.load_vectorstore", return_value=mem_vs), patch(
            "app.rag_chain.load_vectorstore", return_value=mem_vs
        ):
            up = self.client.post(
                "/api/documents/upload",
                headers=self.headers,
                files={
                    "file": (
                        "stipend_policy.txt",
                        b"Eligible employees receive a $300 home office stipend within 60 days.",
                        "text/plain",
                    )
                },
            )
            self.assertEqual(up.status_code, 200)
            up_data = up.json()
            self.assertEqual(up_data["status"], "indexed")
            doc_id = up_data["document_id"]

            pipeline = RAGPipeline(require_api_key=False)
            pipeline._vectorstore = mem_vs

            class FakeMsg:
                def __init__(self, content):
                    self.content = content

            with patch("app.main.get_pipeline", return_value=pipeline), patch.object(
                config, "GOOGLE_API_KEY", "test-key"
            ), patch("app.rag_chain.ChatGoogleGenerativeAI") as mock_llm_cls, patch(
                "app.rag_chain.ChatPromptTemplate"
            ) as mock_prompt_cls:
                mock_chain = mock_prompt_cls.from_messages.return_value.__or__.return_value.__or__.return_value
                mock_chain.invoke.return_value = (
                    "Eligible employees receive a $300 home office stipend within 60 days "
                    "[source: stipend_policy.txt, page: 1]."
                )
                mock_llm_cls.return_value.invoke.return_value = FakeMsg("RAG")

                chat_res = self.client.post(
                    "/chat",
                    headers=self.headers,
                    json={"question": "How much is the home office stipend?"},
                )
                self.assertEqual(chat_res.status_code, 200, chat_res.text)
                body = chat_res.json()
                self.assertIn("$300", body["answer"])
                self.assertEqual(body["sources"], ["stipend_policy.txt"])
                self.assertGreaterEqual(len(body["citations"]), 1)
                self.assertTrue(body["citations"][0]["verified"])
                self.assertTrue(body["citations"][0]["provenance_valid"])
                self.assertEqual(body["citations"][0]["document_id"], doc_id)

    def test_evaluate_pipeline_tracks_abstention_accuracy(self):
        class MockAskPipeline:
            def ask(self, question, tenant_id="default"):
                if "dental" in question.lower():
                    return {
                        "answer": "The provided documents do not contain information about dental coverage.",
                        "sources": [],
                        "citations": [],
                        "diagnostics": {"retrieved_chunks": [], "retrieval_latency_ms": 2, "total_latency_ms": 5},
                    }
                return {
                    "answer": "Employees get a $300 stipend within 60 days.",
                    "sources": ["hr_remote_policy.txt"],
                    "citations": [{"source": "hr_remote_policy.txt", "verified": True, "support_score": 0.9}],
                    "diagnostics": {
                        "retrieved_chunks": [
                            {"source": "hr_remote_policy.txt", "text": "one-time $300 stipend within 60 days"}
                        ],
                        "retrieval_latency_ms": 3,
                        "total_latency_ms": 12,
                    },
                }

        mini_set = [
            {
                "id": "q1",
                "question": "How much is the stipend?",
                "expected_sources": ["hr_remote_policy.txt"],
                "expected_keywords": ["$300"],
                "expected_answer": "$300 stipend within 60 days.",
                "expected_abstain": False,
            },
            {
                "id": "q2",
                "question": "What dental coverage is provided?",
                "expected_sources": [],
                "expected_keywords": [],
                "expected_answer": "Not mentioned.",
                "expected_abstain": True,
            },
        ]
        summary = evaluate_pipeline(MockAskPipeline(), eval_set=mini_set)
        self.assertEqual(summary.mean_abstention_accuracy, 1.0)
        self.assertEqual(summary.mean_hit_rate, 1.0)
        self.assertGreater(summary.p50_latency_ms, 0)
        self.assertEqual(summary.error_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
