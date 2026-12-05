"""
Tests for Managed, Expiring Sessions with Persistent SQLite Storage.
"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

RAG_ROOT = Path(__file__).resolve().parent.parent
if str(RAG_ROOT) in sys.path:
    sys.path.remove(str(RAG_ROOT))
sys.path.insert(0, str(RAG_ROOT))

from app.session_manager import ManagedSessionManager


class TestSessionManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_sessions.db"
        self.manager = ManagedSessionManager(
            db_path=self.db_path,
            ttl_seconds=1,  # Short 1-second TTL for testing
            max_active_sessions=3,
            max_turns=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_session_lifecycle(self):
        """Verify adding turns, fetching history, and clearing sessions."""
        sess_id = "test_sess_01"
        self.assertEqual(len(self.manager.get_history(sess_id)), 0)

        self.manager.append_turn(sess_id, "What is the policy?", "Remote work is 3 days.")
        history = self.manager.get_history(sess_id)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0], ("human", "What is the policy?"))
        self.assertEqual(history[1], ("ai", "Remote work is 3 days."))

        cleared = self.manager.clear_session(sess_id)
        self.assertTrue(cleared)
        self.assertEqual(len(self.manager.get_history(sess_id)), 0)

    def test_session_sliding_window_turns(self):
        """Verify that conversation history is truncated to max_turns."""
        sess_id = "window_test"
        # max_turns is 2, so at most 4 messages (2 human + 2 ai)
        self.manager.append_turn(sess_id, "Q1", "A1")
        self.manager.append_turn(sess_id, "Q2", "A2")
        self.manager.append_turn(sess_id, "Q3", "A3")

        history = self.manager.get_history(sess_id)
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0], ("human", "Q2"))
        self.assertEqual(history[-1], ("ai", "A3"))

    def test_session_ttl_expiration(self):
        """Verify that sessions inactive longer than TTL are evicted automatically."""
        sess_id = "ttl_test"
        self.manager.append_turn(sess_id, "Hello", "Hi there")
        self.assertEqual(len(self.manager.get_history(sess_id)), 2)

        # Sleep past 1 second TTL
        time.sleep(1.1)

        # Subsequent retrieval must find session expired and return empty list
        expired_history = self.manager.get_history(sess_id)
        self.assertEqual(len(expired_history), 0)

    def test_capacity_lru_pruning(self):
        """Verify oldest sessions are pruned when exceeding max_active_sessions."""
        # max_active_sessions is 3
        self.manager.append_turn("s1", "Q1", "A1")
        time.sleep(0.01)
        self.manager.append_turn("s2", "Q2", "A2")
        time.sleep(0.01)
        self.manager.append_turn("s3", "Q3", "A3")
        time.sleep(0.01)
        # 4th session pushes count past max_active_sessions
        self.manager.append_turn("s4", "Q4", "A4")

        stats = self.manager.get_stats()
        self.assertLessEqual(stats["total_stored_sessions"], 3)

    def test_session_tenant_ownership_isolation(self):
        """Verify another tenant cannot read, append to, or clear a user's session."""
        self.manager.append_turn("private_sess", "My secret?", "Secret answer.", tenant_id="alice")
        self.assertEqual(len(self.manager.get_history("private_sess", tenant_id="alice")), 2)

        with self.assertRaises(PermissionError):
            self.manager.get_history("private_sess", tenant_id="bob")
        with self.assertRaises(PermissionError):
            self.manager.append_turn("private_sess", "Hijack", "No", tenant_id="bob")
        with self.assertRaises(PermissionError):
            self.manager.clear_session("private_sess", tenant_id="bob")


if __name__ == "__main__":
    unittest.main()

