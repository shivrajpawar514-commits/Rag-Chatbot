"""
Unit and Integration Tests for Document Ingestion, Idempotency, Validation, and Metadata.
"""

import sys
import tempfile
import unittest
from pathlib import Path
import zipfile

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app import config
from app.document_store import compute_document_id, get_document_store, reset_document_store
from app.ingestion import (
    Document,
    DocumentValidationError,
    ScannedOrEmptyDocumentError,
    chunk_documents,
    index_single_document,
    ingest,
    resolve_safe_upload_path,
    sanitize_display_filename,
    validate_extension,
    validate_file_signature_and_content,
)


class FakeVectorStore:
    """In-memory vectorstore double supporting Chroma-style add_documents, delete(where=...), get()."""

    def __init__(self):
        self.records = {}  # id -> {"document": str, "metadata": dict}

    def add_documents(self, documents, ids):
        for doc, cid in zip(documents, ids):
            self.records[cid] = {
                "document": doc.page_content,
                "metadata": dict(doc.metadata),
            }

    def delete(self, where=None):
        if not where:
            return
        to_del = []
        for cid, rec in self.records.items():
            if all(rec["metadata"].get(k) == v for k, v in where.items()):
                to_del.append(cid)
        for cid in to_del:
            del self.records[cid]

    def get(self):
        ids = list(self.records.keys())
        return {
            "ids": ids,
            "documents": [self.records[i]["document"] for i in ids],
            "metadatas": [self.records[i]["metadata"] for i in ids],
        }


class TestIngestionPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.orig_docs = config.DOCUMENTS_DIR
        self.orig_vs = config.VECTORSTORE_DIR
        self.orig_db = config.METADATA_DB_PATH
        config.DOCUMENTS_DIR = self.tmp_path / "documents"
        config.VECTORSTORE_DIR = self.tmp_path / "vectorstore"
        config.METADATA_DB_PATH = self.tmp_path / "documents.db"
        config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        reset_document_store()

    def tearDown(self):
        reset_document_store()
        config.DOCUMENTS_DIR = self.orig_docs
        config.VECTORSTORE_DIR = self.orig_vs
        config.METADATA_DB_PATH = self.orig_db
        self.tmp.cleanup()

    def test_sanitize_display_filename_blocks_traversal(self):
        self.assertEqual(sanitize_display_filename("../../etc/passwd.txt"), "passwd.txt")
        self.assertEqual(sanitize_display_filename("C:\\Users\\evil\\..\\secret.pdf"), "secret.pdf")
        self.assertEqual(sanitize_display_filename("résumé_2026_日本語.md"), "résumé_2026_日本語.md")
        with self.assertRaises(DocumentValidationError):
            sanitize_display_filename("../")
        with self.assertRaises(DocumentValidationError):
            sanitize_display_filename("bad\x00file.txt")

    def test_resolve_safe_upload_path_prevents_escape(self):
        with self.assertRaises(DocumentValidationError):
            resolve_safe_upload_path(config.DOCUMENTS_DIR, "../../escape.txt")
        safe = resolve_safe_upload_path(config.DOCUMENTS_DIR, "abc123.txt")
        self.assertEqual(safe.parent, config.DOCUMENTS_DIR.resolve())

    def test_validate_signatures_and_reject_corrupt_files(self):
        # Empty file
        empty_txt = self.tmp_path / "empty.txt"
        empty_txt.write_bytes(b"")
        with self.assertRaises(DocumentValidationError):
            validate_file_signature_and_content(empty_txt, ".txt")

        # Spoofed PDF
        fake_pdf = self.tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"NOT_A_PDF_HEADER")
        with self.assertRaises(DocumentValidationError):
            validate_file_signature_and_content(fake_pdf, ".pdf")

        # Binary content disguised as .txt
        bin_txt = self.tmp_path / "bin.txt"
        bin_txt.write_bytes(b"\x7fELF\x00\x01\x02")
        with self.assertRaises(DocumentValidationError):
            validate_file_signature_and_content(bin_txt, ".txt")

        # Valid DOCX structure vs invalid zip
        bad_docx = self.tmp_path / "bad.docx"
        with zipfile.ZipFile(bad_docx, "w") as zf:
            zf.writestr("random.txt", "hello")
        with self.assertRaises(DocumentValidationError):
            validate_file_signature_and_content(bad_docx, ".docx")

        with self.assertRaises(DocumentValidationError):
            validate_extension("malware.exe")

    def test_deterministic_chunk_ids_and_reingestion_idempotency(self):
        doc_file = config.DOCUMENTS_DIR / "policy.txt"
        doc_file.write_text("Remote employees get a $300 stipend within 60 days.", encoding="utf-8")

        fake_vs = FakeVectorStore()
        count1 = ingest(config.DOCUMENTS_DIR, tenant_id="alice", vectorstore=fake_vs)
        self.assertGreaterEqual(count1, 1)
        ids_first = set(fake_vs.records.keys())

        # Re-ingesting the same unchanged file must not create duplicate chunks
        count2 = ingest(config.DOCUMENTS_DIR, tenant_id="alice", vectorstore=fake_vs)
        self.assertEqual(count1, count2)
        self.assertEqual(set(fake_vs.records.keys()), ids_first)

        # Updating the document content must replace old chunks without leaving stale ones
        doc_file.write_text("Updated policy: Remote employees get a $500 stipend.", encoding="utf-8")
        doc_id = compute_document_id("alice", "policy.txt")
        index_single_document(doc_id, tenant_id="alice", vectorstore=fake_vs)

        texts = [r["document"] for r in fake_vs.records.values()]
        self.assertEqual(len(texts), 1)
        self.assertIn("$500", texts[0])
        self.assertNotIn("$300", texts[0])

    def test_scanned_empty_pdf_rejected_cleanly(self):
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("pypdf not installed")

        blank_pdf = config.DOCUMENTS_DIR / "scanned.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with blank_pdf.open("wb") as f:
            writer.write(f)

        store = get_document_store()
        doc_id = compute_document_id("alice", "scanned.pdf")
        store.upsert_uploaded_document(
            tenant_id="alice",
            original_filename="scanned.pdf",
            stored_filename="scanned.pdf",
            extension=".pdf",
            size_bytes=blank_pdf.stat().st_size,
            content_hash="abc",
            document_id=doc_id,
        )

        with self.assertRaises(ScannedOrEmptyDocumentError):
            index_single_document(doc_id, tenant_id="alice", vectorstore=FakeVectorStore())

        rec = store.get_document(doc_id, tenant_id="alice")
        self.assertEqual(rec["status"], "failed")
        self.assertIn("No extractable text", rec["error_message"])

    def test_chunk_metadata_preserves_provenance(self):
        docs = [
            Document(
                page_content="First sentence. " * 20,
                metadata={"source": "handbook.pdf", "page": 3, "document_id": "doc123", "tenant_id": "bob"},
            )
        ]
        chunks = chunk_documents(docs)
        self.assertGreaterEqual(len(chunks), 1)
        for c in chunks:
            self.assertEqual(c.metadata["document_id"], "doc123")
            self.assertEqual(c.metadata["tenant_id"], "bob")
            self.assertEqual(c.metadata["source"], "handbook.pdf")
            self.assertEqual(c.metadata["page"], 3)
            self.assertIn("doc123:p3:", c.metadata["chunk_id"])
            self.assertIn("char_start", c.metadata)
            self.assertIn("char_end", c.metadata)


if __name__ == "__main__":
    unittest.main()
