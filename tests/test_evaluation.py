"""
Tests for Evaluation Set, Decoupled Metrics, and Hyperparameter Grid Search.
"""
import sys
import unittest
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app.evaluation import (
    load_evaluation_set,
    compute_token_f1,
    compute_retrieval_metrics,
    run_parameter_grid_search,
)


class TestEvaluation(unittest.TestCase):

    def test_load_fixed_evaluation_set(self):
        """Verify the evaluation dataset loads and contains positive and negative test cases."""
        items = load_evaluation_set()
        self.assertGreaterEqual(len(items), 5)
        for item in items:
            self.assertIn("id", item)
            self.assertIn("question", item)
            self.assertIn("expected_answer", item)
            self.assertIn("expected_sources", item)
            self.assertIn("category", item)

        # Check negative control presence
        negative_controls = [i for i in items if i.get("expected_abstain") is True]
        self.assertGreaterEqual(len(negative_controls), 1)

    def test_token_f1_metrics(self):
        """Verify token precision, recall, and F1 calculations."""
        # Exact match
        p, r, f1 = compute_token_f1("Remote work up to 3 days", "Remote work up to 3 days")
        self.assertEqual(f1, 1.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(r, 1.0)

        # Partial match
        p, r, f1 = compute_token_f1("Remote work 3 days per week", "Remote work up to 3 days")
        self.assertGreater(f1, 0.5)
        self.assertLess(f1, 1.0)

        # Completely disjoint
        p, r, f1 = compute_token_f1("Completely different statement", "Remote work up to 3 days")
        self.assertEqual(f1, 0.0)

    def test_retrieval_quality_metrics(self):
        """Verify retrieval metrics are calculated independently of answer quality."""
        # Rank 1 hit
        ret = compute_retrieval_metrics(
            retrieved_sources=["sample_hr_policy.txt", "other.txt"],
            retrieved_text="All full-time employees who completed 90-day probationary period.",
            expected_sources=["sample_hr_policy.txt"],
            expected_keywords=["90-day", "probationary"],
            latency_ms=15,
        )
        self.assertEqual(ret.hit_rate, 1.0)
        self.assertEqual(ret.reciprocal_rank, 1.0)
        self.assertEqual(ret.keyword_coverage, 1.0)
        self.assertEqual(ret.retrieval_latency_ms, 15)

        # Rank 2 hit
        ret_rank2 = compute_retrieval_metrics(
            retrieved_sources=["other.txt", "sample_hr_policy.txt"],
            retrieved_text="Relevant text here with 90-day.",
            expected_sources=["sample_hr_policy.txt"],
            expected_keywords=["90-day", "missing_word"],
            latency_ms=25,
        )
        self.assertEqual(ret_rank2.hit_rate, 1.0)
        self.assertEqual(ret_rank2.reciprocal_rank, 0.5)
        self.assertEqual(ret_rank2.keyword_coverage, 0.5)

        # Miss
        ret_miss = compute_retrieval_metrics(
            retrieved_sources=["unrelated.txt"],
            retrieved_text="Irrelevant text.",
            expected_sources=["sample_hr_policy.txt"],
            expected_keywords=["90-day"],
            latency_ms=20,
        )
        self.assertEqual(ret_miss.hit_rate, 0.0)
        self.assertEqual(ret_miss.reciprocal_rank, 0.0)
        self.assertEqual(ret_miss.keyword_coverage, 0.0)

    def test_hyperparameter_grid_search(self):
        """Verify testing of chunk size, overlap, embedding models, and Top-K settings."""
        results = run_parameter_grid_search(
            chunk_sizes=[300, 600],
            chunk_overlaps=[50],
            embedding_models=["sentence-transformers/all-MiniLM-L6-v2"],
            top_ks=[2, 4],
        )
        self.assertIn("leaderboard", results)
        self.assertIn("best_configuration", results)
        self.assertGreater(results["total_experiments"], 0)
        best = results["best_configuration"]
        self.assertIn("hit_rate", best)
        self.assertIn("mrr", best)
        self.assertIn("keyword_coverage", best)


if __name__ == "__main__":
    unittest.main()

