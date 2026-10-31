"""
Tests for Structured Citations and Passage Support Verification.
"""
import sys
import unittest
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app.citations import (
    verify_passage_support,
    build_and_verify_citations,
    extract_factual_tokens,
)


class TestCitations(unittest.TestCase):

    def test_extract_factual_tokens(self):
        """Verify extraction of numeric, currency, and high-information words."""
        text = "The stipend is $300 and must be claimed within 60 days of eligibility."
        tokens = extract_factual_tokens(text)
        self.assertIn("$300", tokens)
        self.assertIn("60 days", tokens)
        self.assertIn("stipend", tokens)
        self.assertIn("eligibility", tokens)

    def test_passage_support_verified(self):
        """Passage containing claimed facts must be verified as supporting."""
        passage = (
            "Equipment: The company provides a laptop and a one-time $300 home office stipend "
            "for eligible remote employees. Requests must be submitted within 60 days of eligibility."
        )
        answer = "Eligible employees receive a laptop and a $300 home office stipend submitted within 60 days."

        is_verified, score, rationale = verify_passage_support(answer, passage)
        self.assertTrue(is_verified)
        self.assertGreaterEqual(score, 0.5)
        self.assertIn("Verified", rationale)

    def test_passage_support_unverified(self):
        """Passage missing claimed facts must be flagged as unverified."""
        passage = (
            "Equipment: The company provides a laptop and a one-time $300 home office stipend."
        )
        answer = "The company provides a $15,000 relocation bonus and 40 days off."

        is_verified, score, rationale = verify_passage_support(answer, passage)
        self.assertFalse(is_verified)
        self.assertIn("Unverified", rationale)

    def test_build_and_verify_citations_ranking(self):
        """Verified citations must be prioritized and include page and chunk details."""
        chunks = [
            {
                "source": "unrelated.txt",
                "page": 2,
                "chunk_id": "unrelated.txt:p2:c1",
                "text": "General parking guidelines for the office parking lot.",
                "similarity": 75.0,
            },
            {
                "source": "sample_hr_policy.txt",
                "page": 1,
                "chunk_id": "sample_hr_policy.txt:p1:c0",
                "text": "Internet reimbursement of up to $50/month is available for remote workers.",
                "similarity": 90.0,
            },
        ]
        answer = "Employees working remotely can claim internet reimbursement up to $50/month."

        citations = build_and_verify_citations(answer, chunks)
        self.assertEqual(len(citations), 2)
        # Top citation must be the verified one
        self.assertTrue(citations[0].verified)
        self.assertEqual(citations[0].source, "sample_hr_policy.txt")
        self.assertEqual(citations[0].page, 1)
        self.assertEqual(citations[0].chunk_id, "sample_hr_policy.txt:p1:c0")


if __name__ == "__main__":
    unittest.main()
