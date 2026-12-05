"""
Unit and Integration Tests for BM25 Edge Cases, Hybrid RRF, Tenant Isolation,
Query Routing Failure Handling, and Hierarchical Summarization (>10 chunks).
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app import config
from app.document_store import reset_document_store
from app.ingestion import Document
from app.rag_chain import (
    RAGPipeline,
    SimpleBM25,
    calculate_heuristic_overlap_scores,
    parse_router_output,
)


class FakeDenseAndStore:
    """In-memory vectorstore supporting similarity_search_with_score(filter=...) and get()."""

    def __init__(self, items):
        # items: list of (Document, distance_score)
        self.items = items

    def get(self):
        return {
            "ids": [d.metadata["chunk_id"] for d, _ in self.items],
            "documents": [d.page_content for d, _ in self.items],
            "metadatas": [d.metadata for d, _ in self.items],
        }

    def similarity_search_with_score(self, query, k=4, filter=None):
        q_tokens = set(query.lower().split())
        matched = []
        for doc, base_dist in self.items:
            if filter:
                if not all(doc.metadata.get(fk) == fv for fk, fv in filter.items()):
                    continue
            overlap = len(q_tokens.intersection(set(doc.page_content.lower().split())))
            dist = max(0.05, base_dist - overlap * 0.1)
            matched.append((doc, dist))
        matched.sort(key=lambda x: x[1])
        return matched[:k]


class TestRetrievalAndPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_db = config.METADATA_DB_PATH
        config.METADATA_DB_PATH = Path(self.tmp.name) / "documents.db"
        reset_document_store()

    def tearDown(self):
        reset_document_store()
        config.METADATA_DB_PATH = self.orig_db
        self.tmp.cleanup()

    def test_bm25_empty_and_zero_token_corpus_no_zero_division(self):
        bm25_empty = SimpleBM25([])
        self.assertEqual(bm25_empty.score("anything"), [])
        self.assertEqual(bm25_empty.search_top_k("anything", k=5), [])

        bm25_punct = SimpleBM25([{"text": "!!! --- ..."}, {"text": "   "}])
        self.assertEqual(bm25_punct.score("policy"), [])
        self.assertEqual(bm25_punct.search_top_k("policy", k=5), [])

    def test_bm25_inverted_index_and_tenant_filter(self):
        corpus = [
            {"text": "Alice private stipend is $900.", "tenant_id": "alice"},
            {"text": "Bob private stipend is $400.", "tenant_id": "bob"},
            {"text": "General parking rules.", "tenant_id": "alice"},
        ]
        bm25 = SimpleBM25(corpus)
        alice_hits = bm25.search_top_k("stipend", k=5, allowed_indices={0, 2})
        self.assertEqual(len(alice_hits), 1)
        self.assertEqual(alice_hits[0][0], 0)

    def test_parse_router_output_rejects_error_strings(self):
        self.assertEqual(parse_router_output("GENERAL"), "GENERAL")
        self.assertEqual(parse_router_output("summary"), "SUMMARY")
        self.assertEqual(parse_router_output("Error: SUMMARY model timeout"), "RAG")
        self.assertEqual(parse_router_output("unexpected output"), "RAG")
        self.assertEqual(parse_router_output(None), "RAG")

    def test_tenant_isolation_across_vector_and_bm25(self):
        docs = [
            (
                Document(
                    page_content="Alice secret project Falcon budget is $750,000.",
                    metadata={"source": "alice.txt", "document_id": "doc_a", "tenant_id": "alice", "page": 1, "chunk_id": "doc_a:p1:c0"},
                ),
                0.2,
            ),
            (
                Document(
                    page_content="Bob public onboarding schedule starts Monday.",
                    metadata={"source": "bob.txt", "document_id": "doc_b", "tenant_id": "bob", "page": 1, "chunk_id": "doc_b:p1:c0"},
                ),
                0.2,
            ),
        ]
        pipeline = RAGPipeline(require_api_key=False)
        pipeline._vectorstore = FakeDenseAndStore(docs)

        # Bob querying for Falcon must NOT retrieve Alice's document via hybrid or dense or BM25
        for mode in ("standard", "bm25", "hybrid"):
            _, chunks, _, _ = pipeline.retrieve_candidates(
                "What is project Falcon budget?",
                mode=mode,
                top_k=4,
                tenant_id="bob",
            )
            sources = [c["source"] for c in chunks]
            self.assertNotIn("alice.txt", sources)

    def test_summary_covers_more_than_10_chunks_with_final_chunk_fact(self):
        # 25 chunks with a critical fact deliberately placed in chunk #25
        docs = []
        for idx in range(24):
            docs.append((
                Document(
                    page_content=f"Section {idx + 1}: Routine administrative note number {idx + 1}. " * 15,
                    metadata={
                        "source": "big_manual.pdf",
                        "document_id": "doc_big",
                        "tenant_id": "alice",
                        "page": (idx // 3) + 1,
                        "chunk_index": idx,
                        "chunk_id": f"doc_big:p1:c{idx}",
                    },
                ),
                0.3,
            ))
        docs.append((
            Document(
                page_content="FINAL CLAUSE: Emergency evacuation code is DELTA-991.",
                metadata={
                    "source": "big_manual.pdf",
                    "document_id": "doc_big",
                    "tenant_id": "alice",
                    "page": 9,
                    "chunk_index": 24,
                    "chunk_id": "doc_big:p9:c24",
                },
            ),
            0.3,
        ))

        pipeline = RAGPipeline(require_api_key=False)
        pipeline._vectorstore = FakeDenseAndStore(docs)

        with patch.object(config, "SUMMARY_BATCH_CHAR_BUDGET", 2500), patch.object(
            pipeline, "_invoke_llm_with_timeout", side_effect=lambda prompt, **kw: f"Summary chunk note: {prompt[-120:]}"
        ):
            _, chunks, consolidated, meta = pipeline._hierarchical_summarize(
                "Summarize all documents", tenant_id="alice"
            )

        self.assertEqual(meta["total_chunks"], 25)
        self.assertEqual(meta["processed_chunks"], 25)
        self.assertGreater(meta["batches"], 1)
        all_texts = " ".join(c["text"] for c in chunks)
        self.assertIn("DELTA-991", all_texts)
        self.assertIsNotNone(consolidated)

    def test_query_router_timeout_falls_back_to_rag(self):
        pipeline = RAGPipeline(require_api_key=False)
        with patch.object(pipeline, "_invoke_llm_with_timeout", side_effect=TimeoutError("timeout")):
            route, latency = pipeline._classify_query(
                "What is the remote work stipend?", query_router_enabled=True, rag_mode="standard"
            )
        self.assertEqual(route, "RAG")
        self.assertGreaterEqual(latency, 0)

    def test_heuristic_scores_labeled_explicitly(self):
        scores = calculate_heuristic_overlap_scores("What is stipend?", "Stipend is $300.", "Stipend is $300.")
        self.assertTrue(scores["is_heuristic"])
        self.assertIn("lexical_context_overlap", scores)
        self.assertNotIn("groundedness", scores)


if __name__ == "__main__":
    unittest.main()
