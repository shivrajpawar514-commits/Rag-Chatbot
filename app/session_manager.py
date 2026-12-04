"""
Managed, Expiring Session Storage with Persistent SQLite Backend and Tenant Isolation.

Features:
- Replaces unbounded in-memory dictionaries to prevent memory leaks and DoS
- Enforces session ownership via authenticated tenant_id
- Automatic TTL expiration for inactive sessions
- Persistent storage for cross-process and multi-worker continuity
- LRU eviction when capacity bounds are reached
- Sliding window max-turns history truncation
"""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app import config

logger = logging.getLogger(__name__)


class ManagedSessionManager:
    """
    Thread-safe, process-safe session manager backed by SQLite with WAL mode.
    Handles tenant ownership, expiring sessions, persistent storage, and history management.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        ttl_seconds: Optional[int] = None,
        max_active_sessions: Optional[int] = None,
        max_turns: Optional[int] = None,
    ):
        self.db_path = Path(db_path or config.SESSIONS_DB_PATH)
        self.ttl_seconds = ttl_seconds or config.SESSION_TTL_SECONDS
        self.max_active_sessions = max_active_sessions or config.MAX_ACTIVE_SESSIONS
        self.max_turns = max_turns or config.MAX_HISTORY_TURNS
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        """Initialize tables, indexes, WAL mode, and migrate legacy schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata TEXT DEFAULT '{}'
                );
            """)
            # Migrate legacy databases missing tenant_id
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "tenant_id" not in cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'"
                )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_tenant ON sessions(tenant_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);")
            conn.commit()

    def get_history(self, session_id: str, tenant_id: str = "default") -> List[Tuple[str, str]]:
        """
        Retrieve conversational turns for a session owned by tenant_id.
        Raises PermissionError if the session exists under a different tenant.
        If the session has expired past TTL, evicts it and returns an empty list.
        """
        now = time.time()
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT updated_at, tenant_id FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            row = cur.fetchone()

            if not row:
                return []

            if row["tenant_id"] != tenant_id:
                raise PermissionError("Access denied: session belongs to another user.")

            updated_at = row["updated_at"]
            if now - updated_at > self.ttl_seconds:
                logger.info("Session expired and cleared", extra={"event": "session_expired"})
                cur.execute(
                    "DELETE FROM sessions WHERE session_id = ? AND tenant_id = ?",
                    (session_id, tenant_id),
                )
                conn.commit()
                return []

            cur.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ? AND tenant_id = ?",
                (now, session_id, tenant_id),
            )
            cur.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            )
            rows = cur.fetchall()
            conn.commit()

            history = [(r["role"], r["content"]) for r in rows]
            max_msgs = self.max_turns * 2
            return history[-max_msgs:] if len(history) > max_msgs else history

    def append_turn(
        self,
        session_id: str,
        human_text: str,
        ai_text: str,
        metadata: Optional[Dict] = None,
        tenant_id: str = "default",
    ):
        """
        Append a conversational turn to a session owned by tenant_id.
        Enforces tenant ownership, sliding window pruning, and LRU capacity eviction.
        """
        now = time.time()
        meta_json = json.dumps(metadata or {})
        max_msgs = self.max_turns * 2

        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT tenant_id FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            existing = cur.fetchone()
            if existing and existing["tenant_id"] != tenant_id:
                raise PermissionError("Access denied: session belongs to another user.")

            cur.execute("""
                INSERT INTO sessions (session_id, tenant_id, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    metadata = excluded.metadata;
            """, (session_id, tenant_id, now, now, meta_json))

            cur.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'human', ?, ?)",
                (session_id, human_text, now),
            )
            cur.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'ai', ?, ?)",
                (session_id, ai_text, now),
            )

            cur.execute("""
                DELETE FROM messages WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                )
            """, (session_id, session_id, max_msgs))

            cur.execute("SELECT COUNT(*) as count FROM sessions")
            total = cur.fetchone()["count"]
            if total > self.max_active_sessions:
                overflow = total - self.max_active_sessions
                cur.execute("""
                    DELETE FROM sessions WHERE session_id IN (
                        SELECT session_id FROM sessions ORDER BY updated_at ASC LIMIT ?
                    )
                """, (overflow,))
                logger.info("Evicted %d oldest sessions due to capacity limit.", overflow)

            conn.commit()

    def clear_session(self, session_id: str, tenant_id: str = "default") -> bool:
        """Delete a session and all its messages if owned by tenant_id."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT tenant_id FROM sessions WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            if not row:
                return False
            if row["tenant_id"] != tenant_id:
                raise PermissionError("Access denied: session belongs to another user.")

            cur.execute(
                "DELETE FROM sessions WHERE session_id = ? AND tenant_id = ?",
                (session_id, tenant_id),
            )
            deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    def cleanup_expired_sessions(self) -> int:
        """Remove all sessions inactive longer than the configured TTL."""
        cutoff = time.time() - self.ttl_seconds
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM sessions WHERE updated_at < ?", (cutoff,))
            count = cur.rowcount
            conn.commit()
            if count > 0:
                logger.info("Cleaned up %d expired sessions.", count)
            return count

    def get_stats(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """Return statistics on active sessions and message counts."""
        now = time.time()
        cutoff = now - self.ttl_seconds
        with self._get_connection() as conn:
            cur = conn.cursor()
            if tenant_id:
                cur.execute("SELECT COUNT(*) as total FROM sessions WHERE tenant_id = ?", (tenant_id,))
                total = cur.fetchone()["total"]
                cur.execute(
                    "SELECT COUNT(*) as active FROM sessions WHERE tenant_id = ? AND updated_at >= ?",
                    (tenant_id, cutoff),
                )
                active = cur.fetchone()["active"]
                cur.execute(
                    """
                    SELECT COUNT(*) as msgs FROM messages m
                    JOIN sessions s ON s.session_id = m.session_id
                    WHERE s.tenant_id = ?
                    """,
                    (tenant_id,),
                )
                msgs = cur.fetchone()["msgs"]
            else:
                cur.execute("SELECT COUNT(*) as total FROM sessions")
                total = cur.fetchone()["total"]
                cur.execute("SELECT COUNT(*) as active FROM sessions WHERE updated_at >= ?", (cutoff,))
                active = cur.fetchone()["active"]
                cur.execute("SELECT COUNT(*) as msgs FROM messages")
                msgs = cur.fetchone()["msgs"]

            return {
                "total_stored_sessions": total,
                "active_sessions": active,
                "expired_sessions": max(0, total - active),
                "total_messages": msgs,
                "ttl_seconds": self.ttl_seconds,
                "max_active_sessions": self.max_active_sessions,
            }


_session_manager_instance: Optional[ManagedSessionManager] = None


def get_session_manager() -> ManagedSessionManager:
    """Return the singleton ManagedSessionManager instance."""
    global _session_manager_instance
    if _session_manager_instance is None:
        _session_manager_instance = ManagedSessionManager()
    return _session_manager_instance


def reset_session_manager() -> None:
    """Reset the singleton instance (used in tests when SESSIONS_DB_PATH changes)."""
    global _session_manager_instance
    _session_manager_instance = None
