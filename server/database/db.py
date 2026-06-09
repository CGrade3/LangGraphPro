"""
SQLite database layer — server side.
Tables:
  - users          : id, username, password_hash, created_at
  - user_agents    : id, user_id, agent_id, agent_name, description, pinned_at
  - user_threads   : id, user_id, user_agent_id, thread_id, agent_id,
                     title, created_at, updated_at

Key design:
  user_agents.id  is the unique identity of a *pinned slot*.
  user_threads.user_agent_id references that slot so each pinned entry
  has its own independent conversation list — even if two slots share the
  same agent_id (assistant_id).
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

_DB_PATH = Path(__file__).parent / "app.db"

# ── Thread-local connection pool ───────────────────────────────────────────
# Re-using one connection per thread avoids the overhead of opening/closing
# a new sqlite3 connection on every request (~0.3 ms per open on localhost).
# WAL mode (set once at init) makes reads non-blocking and writes faster.
_tls = threading.local()


def _get_conn() -> sqlite3.Connection:
    conn = getattr(_tls, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")   # faster writes, non-blocking reads
        conn.execute("PRAGMA synchronous = NORMAL")  # safe + faster than FULL
        conn.execute("PRAGMA cache_size = -8000")    # 8 MB page cache
        _tls.conn = conn
    return conn


def reset_db() -> None:
    """
    ⚠ DROP all tables and recreate them from scratch.
    All users, agents, and conversations will be permanently deleted.
    """
    with _get_conn() as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS user_threads;
            DROP TABLE IF EXISTS user_agents;
            DROP TABLE IF EXISTS users;
            """
        )
    init_db()


def init_db() -> None:
    """Create tables if they don't exist yet, and migrate existing DBs."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    NOT NULL UNIQUE,
                password_hash TEXT    NOT NULL,
                created_at    TEXT    NOT NULL
            );

            -- One row per pinned agent slot (duplicates of the same agent_id allowed).
            CREATE TABLE IF NOT EXISTS user_agents (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                agent_id    TEXT    NOT NULL,
                agent_name  TEXT    NOT NULL DEFAULT '',
                description TEXT    NOT NULL DEFAULT '',
                pinned_at   TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_threads (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                user_agent_id INTEGER NOT NULL DEFAULT 0,
                thread_id     TEXT    NOT NULL,
                agent_id      TEXT    NOT NULL DEFAULT '',
                title         TEXT    NOT NULL DEFAULT 'New Conversation',
                created_at    TEXT    NOT NULL,
                updated_at    TEXT    NOT NULL
            );
            """
        )
        # ── Migration for existing databases that lack user_agent_id ──────────
        try:
            conn.execute(
                "ALTER TABLE user_threads ADD COLUMN user_agent_id INTEGER NOT NULL DEFAULT 0"
            )
        except Exception:
            pass   # column already exists — that's fine


# ──────────────────────────────────────────────
# User helpers
# ──────────────────────────────────────────────

def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def register_user(username: str, password: str) -> dict | None:
    """Create a new user. Returns user row dict or None if username exists."""
    pw_hash = _hash_password(password)
    now = datetime.now().isoformat()
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, pw_hash, now),
            )
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            return dict(row) if row else None
    except sqlite3.IntegrityError:
        return None


def login_user(username: str, password: str) -> dict | None:
    """Validate credentials. Returns user dict or None."""
    pw_hash = _hash_password(password)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND password_hash = ?",
            (username, pw_hash),
        ).fetchone()
        return dict(row) if row else None


# ──────────────────────────────────────────────
# User-agent (pinned agent slot) helpers
# ──────────────────────────────────────────────

def add_user_agent(
    user_id: int,
    agent_id: str,
    agent_name: str,
    description: str = "",
) -> dict:
    """
    Pin an agent to the user's personal list.
    Each call creates an independent slot with its own unique ``id``,
    so duplicates are intentionally allowed.
    Returns the new row dict (including ``id``).
    """
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO user_agents "
            "(user_id, agent_id, agent_name, description, pinned_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, agent_id, agent_name, description, now),
        )
        row = conn.execute(
            "SELECT * FROM user_agents WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def get_user_agents(user_id: int) -> list[dict]:
    """Return all pinned agent slots for a user (newest first)."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM user_agents WHERE user_id = ? ORDER BY pinned_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def remove_user_agent(row_id: int, user_id: int) -> None:
    """
    Remove one pinned-agent slot and **only its own conversations**.

    Because each slot has a unique ``user_agent_id`` in ``user_threads``,
    other slots that share the same ``agent_id`` keep their conversations.
    """
    with _get_conn() as conn:
        # Verify ownership
        row = conn.execute(
            "SELECT id FROM user_agents WHERE id = ? AND user_id = ?",
            (row_id, user_id),
        ).fetchone()
        if not row:
            return
        # Delete only the threads that belong to THIS slot
        conn.execute(
            "DELETE FROM user_threads WHERE user_agent_id = ? AND user_id = ?",
            (row_id, user_id),
        )
        # Delete the slot itself
        conn.execute(
            "DELETE FROM user_agents WHERE id = ? AND user_id = ?",
            (row_id, user_id),
        )


# ──────────────────────────────────────────────
# Thread / conversation helpers
# ──────────────────────────────────────────────

def add_thread(
    user_id: int,
    thread_id: str,
    agent_id: str,
    user_agent_id: int = 0,
    title: str = "New Conversation",
) -> dict:
    """
    Record a new thread.

    Parameters
    ----------
    user_agent_id : int
        The ``user_agents.id`` of the pinned slot this thread belongs to.
        Conversations are isolated per slot, not per agent_id.
    """
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO user_threads "
            "(user_id, user_agent_id, thread_id, agent_id, title, "
            "created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, user_agent_id, thread_id, agent_id, title, now, now),
        )
        row = conn.execute(
            "SELECT * FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (thread_id, user_id),
        ).fetchone()
        return dict(row)


def get_threads(
    user_id: int,
    user_agent_id: int | None = None,
) -> list[dict]:
    """
    Return threads for a user, filtered by the pinned-slot id.

    Parameters
    ----------
    user_agent_id : int | None
        Filter by ``user_agents.id`` (the slot).  Pass ``None`` to get all.
    """
    with _get_conn() as conn:
        if user_agent_id:
            rows = conn.execute(
                "SELECT * FROM user_threads "
                "WHERE user_id = ? AND user_agent_id = ? "
                "ORDER BY updated_at DESC",
                (user_id, user_agent_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM user_threads WHERE user_id = ? "
                "ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def update_thread_title(thread_id: str, title: str) -> None:
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET title = ?, updated_at = ? "
            "WHERE thread_id = ?",
            (title, now, thread_id),
        )


def touch_thread(thread_id: str) -> None:
    """Update the updated_at timestamp."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET updated_at = ? WHERE thread_id = ?",
            (now, thread_id),
        )


def delete_thread(thread_id: str, user_id: int) -> None:
    with _get_conn() as conn:
        conn.execute(
            "DELETE FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (thread_id, user_id),
        )
