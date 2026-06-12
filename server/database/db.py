"""SQLite database layer for the local user service."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

_DB_PATH = Path(__file__).parent / "app.db"
_tls = threading.local()


def _get_conn() -> sqlite3.Connection:
    conn = getattr(_tls, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA cache_size = -8000")
        _tls.conn = conn
    return conn


def reset_db() -> None:
    """Drop all tables and recreate them from scratch."""
    with _get_conn() as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS workflows;
            DROP TABLE IF EXISTS graph_threads;
            DROP TABLE IF EXISTS user_threads;
            DROP TABLE IF EXISTS user_agents;
            DROP TABLE IF EXISTS users;
            """
        )
    init_db()


def init_db() -> None:
    """Create tables if needed and migrate older databases in place."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                username       TEXT    NOT NULL UNIQUE,
                password_hash  TEXT    NOT NULL,
                working_folder TEXT    NOT NULL DEFAULT '',
                created_at     TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_agents (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                agent_id    TEXT    NOT NULL,
                agent_name  TEXT    NOT NULL DEFAULT '',
                description TEXT    NOT NULL DEFAULT '',
                item_type   TEXT    NOT NULL DEFAULT 'assistant',
                workflow_id TEXT    NOT NULL DEFAULT '',
                pinned_at   TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_threads (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                user_agent_id INTEGER NOT NULL DEFAULT 0,
                thread_id     TEXT    NOT NULL,
                agent_id      TEXT    NOT NULL DEFAULT '',
                title         TEXT    NOT NULL DEFAULT 'New Conversation',
                state_json    TEXT    NOT NULL DEFAULT '{}',
                created_at    TEXT    NOT NULL,
                updated_at    TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS graph_threads (
                thread_id     TEXT PRIMARY KEY,
                assistant_id  TEXT NOT NULL DEFAULT '',
                graph_id      TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workflows (
                workflow_id   TEXT PRIMARY KEY,
                user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name          TEXT NOT NULL,
                description   TEXT NOT NULL DEFAULT '',
                definition_json TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );
            """
        )

        migrations = (
            "ALTER TABLE user_threads ADD COLUMN user_agent_id INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE user_threads ADD COLUMN state_json TEXT NOT NULL DEFAULT '{}'",
            "ALTER TABLE users ADD COLUMN working_folder TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE user_agents ADD COLUMN item_type TEXT NOT NULL DEFAULT 'assistant'",
            "ALTER TABLE user_agents ADD COLUMN workflow_id TEXT NOT NULL DEFAULT ''",
        )
        for sql in migrations:
            try:
                conn.execute(sql)
            except Exception:
                pass


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def register_user(username: str, password: str) -> dict | None:
    """Create a new user. Return the row dict or None if username exists."""
    pw_hash = _hash_password(password)
    now = datetime.now().isoformat()
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, pw_hash, now),
            )
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            return dict(row) if row else None
    except sqlite3.IntegrityError:
        return None


def login_user(username: str, password: str) -> dict | None:
    """Validate credentials. Return the user row dict or None."""
    pw_hash = _hash_password(password)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? AND password_hash = ?",
            (username, pw_hash),
        ).fetchone()
        return dict(row) if row else None


def get_user_settings(user_id: int) -> dict | None:
    """Return persisted per-user settings."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, username, working_folder FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def update_working_folder(user_id: int, working_folder: str) -> dict | None:
    """Persist the user's working folder and return the updated row."""
    with _get_conn() as conn:
        conn.execute(
            "UPDATE users SET working_folder = ? WHERE id = ?",
            (working_folder, user_id),
        )
        row = conn.execute(
            "SELECT id, username, working_folder FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def add_user_agent(
    user_id: int,
    agent_id: str,
    agent_name: str,
    description: str = "",
    item_type: str = "assistant",
    workflow_id: str = "",
) -> dict:
    """Pin an agent to the user's personal list."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO user_agents "
            "(user_id, agent_id, agent_name, description, item_type, workflow_id, pinned_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, agent_id, agent_name, description, item_type, workflow_id, now),
        )
        row = conn.execute(
            "SELECT * FROM user_agents WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        return dict(row)


def get_user_agents(user_id: int) -> list[dict]:
    """Return all pinned agent slots for a user."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM user_agents WHERE user_id = ? ORDER BY pinned_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def create_workflow(
    user_id: int,
    workflow_id: str,
    name: str,
    description: str = "",
    definition: dict | None = None,
) -> dict:
    now = datetime.now().isoformat()
    raw_definition = json.dumps(definition or {}, ensure_ascii=False)
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO workflows
            (workflow_id, user_id, name, description, definition_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (workflow_id, user_id, name, description, raw_definition, now, now),
        )
        row = conn.execute(
            "SELECT * FROM workflows WHERE workflow_id = ? AND user_id = ?",
            (workflow_id, user_id),
        ).fetchone()
    return _workflow_row_to_dict(row)


def update_workflow(
    user_id: int,
    workflow_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    definition: dict | None = None,
) -> dict | None:
    current = get_workflow(user_id, workflow_id)
    if current is None:
        return None
    next_name = str(name if name is not None else current["name"])
    next_description = str(
        description if description is not None else current["description"]
    )
    next_definition = definition if definition is not None else current["definition"]
    now = datetime.now().isoformat()
    raw_definition = json.dumps(next_definition or {}, ensure_ascii=False)
    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE workflows
            SET name = ?, description = ?, definition_json = ?, updated_at = ?
            WHERE workflow_id = ? AND user_id = ?
            """,
            (next_name, next_description, raw_definition, now, workflow_id, user_id),
        )
        conn.execute(
            """
            UPDATE user_agents
            SET agent_name = ?, description = ?
            WHERE user_id = ? AND workflow_id = ?
            """,
            (next_name, next_description, user_id, workflow_id),
        )
        row = conn.execute(
            "SELECT * FROM workflows WHERE workflow_id = ? AND user_id = ?",
            (workflow_id, user_id),
        ).fetchone()
    return _workflow_row_to_dict(row)


def get_workflow(user_id: int, workflow_id: str) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM workflows WHERE workflow_id = ? AND user_id = ?",
            (workflow_id, user_id),
        ).fetchone()
    return _workflow_row_to_dict(row)


def list_workflows(user_id: int) -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM workflows WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return [_workflow_row_to_dict(row) for row in rows if row is not None]


def get_workflow_by_id(workflow_id: str) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM workflows WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchone()
    return _workflow_row_to_dict(row)


def delete_workflow(user_id: int, workflow_id: str) -> None:
    with _get_conn() as conn:
        agent_rows = conn.execute(
            "SELECT id FROM user_agents WHERE user_id = ? AND workflow_id = ?",
            (user_id, workflow_id),
        ).fetchall()
        for agent_row in agent_rows:
            conn.execute(
                "DELETE FROM user_threads WHERE user_agent_id = ? AND user_id = ?",
                (int(agent_row["id"]), user_id),
            )
        conn.execute(
            "DELETE FROM user_agents WHERE user_id = ? AND workflow_id = ?",
            (user_id, workflow_id),
        )
        conn.execute(
            "DELETE FROM workflows WHERE user_id = ? AND workflow_id = ?",
            (user_id, workflow_id),
        )


def _workflow_row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {
        "workflow_id": str(row["workflow_id"] or ""),
        "user_id": int(row["user_id"] or 0),
        "name": str(row["name"] or ""),
        "description": str(row["description"] or ""),
        "definition": _decode_json(str(row["definition_json"] or "{}")),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def remove_user_agent(row_id: int, user_id: int) -> None:
    """Remove one pinned agent slot and only its own conversations."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM user_agents WHERE id = ? AND user_id = ?",
            (row_id, user_id),
        ).fetchone()
        if not row:
            return
        conn.execute(
            "DELETE FROM user_threads WHERE user_agent_id = ? AND user_id = ?",
            (row_id, user_id),
        )
        conn.execute(
            "DELETE FROM user_agents WHERE id = ? AND user_id = ?",
            (row_id, user_id),
        )


def add_thread(
    user_id: int,
    thread_id: str,
    agent_id: str,
    user_agent_id: int = 0,
    title: str = "New Conversation",
) -> dict:
    """Record a new thread."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO user_threads "
            "(user_id, user_agent_id, thread_id, agent_id, title, created_at, updated_at) "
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
    """Return threads for a user, optionally filtered by pinned slot id."""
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
                "SELECT * FROM user_threads WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def update_thread_title(thread_id: str, title: str) -> None:
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET title = ?, updated_at = ? WHERE thread_id = ?",
            (title, now, thread_id),
        )


def update_thread_id(thread_id: str, new_thread_id: str, user_id: int) -> dict | None:
    """Replace the LangGraph thread id for an existing conversation row."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET thread_id = ?, updated_at = ? "
            "WHERE thread_id = ? AND user_id = ?",
            (new_thread_id, now, thread_id, user_id),
        )
        row = conn.execute(
            "SELECT * FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (new_thread_id, user_id),
        ).fetchone()
        return dict(row) if row else None


def touch_thread(thread_id: str) -> None:
    """Update the thread's updated_at timestamp."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET updated_at = ? WHERE thread_id = ?",
            (now, thread_id),
        )


def get_thread_state_snapshot(thread_id: str, user_id: int) -> dict | None:
    """Return the persisted thread state snapshot for a user/thread."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT state_json FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (thread_id, user_id),
        ).fetchone()
        if not row:
            return None
        raw = str(row["state_json"] or "").strip()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}


def save_thread_state_snapshot(
    thread_id: str,
    user_id: int,
    state: dict,
) -> dict | None:
    """Persist the latest thread state snapshot and return the thread row."""
    now = datetime.now().isoformat()
    raw = json.dumps(state, ensure_ascii=False)
    with _get_conn() as conn:
        conn.execute(
            "UPDATE user_threads SET state_json = ?, updated_at = ? "
            "WHERE thread_id = ? AND user_id = ?",
            (raw, now, thread_id, user_id),
        )
        row = conn.execute(
            "SELECT * FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (thread_id, user_id),
        ).fetchone()
        return dict(row) if row else None


def delete_thread(thread_id: str, user_id: int) -> None:
    with _get_conn() as conn:
        conn.execute(
            "DELETE FROM user_threads WHERE thread_id = ? AND user_id = ?",
            (thread_id, user_id),
        )


def _decode_json(raw: str) -> dict:
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _graph_thread_row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if not row:
        return None
    return {
        "thread_id": str(row["thread_id"] or ""),
        "assistant_id": str(row["assistant_id"] or ""),
        "graph_id": str(row["graph_id"] or ""),
        "metadata": _decode_json(str(row["metadata_json"] or "{}")),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def add_graph_thread(
    thread_id: str,
    metadata: dict | None = None,
    assistant_id: str = "",
    graph_id: str = "",
) -> dict:
    """Create or return a graph-runtime thread record."""
    now = datetime.now().isoformat()
    raw_metadata = json.dumps(metadata or {}, ensure_ascii=False)
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO graph_threads
            (thread_id, assistant_id, graph_id, metadata_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (thread_id, assistant_id, graph_id, raw_metadata, now, now),
        )
        row = conn.execute(
            "SELECT * FROM graph_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    result = _graph_thread_row_to_dict(row)
    if result is None:
        raise RuntimeError(f"Failed to create graph thread '{thread_id}'.")
    return result


def get_graph_thread(thread_id: str) -> dict | None:
    """Return one graph-runtime thread record."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM graph_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    return _graph_thread_row_to_dict(row)


def bind_graph_thread(thread_id: str, assistant_id: str, graph_id: str) -> dict | None:
    """Bind a graph-runtime thread to an assistant/graph pair."""
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE graph_threads
            SET assistant_id = ?, graph_id = ?, updated_at = ?
            WHERE thread_id = ?
            """,
            (assistant_id, graph_id, now, thread_id),
        )
        row = conn.execute(
            "SELECT * FROM graph_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    return _graph_thread_row_to_dict(row)


def update_graph_thread_metadata(thread_id: str, metadata: dict | None = None) -> dict | None:
    now = datetime.now().isoformat()
    raw_metadata = json.dumps(metadata or {}, ensure_ascii=False)
    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE graph_threads
            SET metadata_json = ?, updated_at = ?
            WHERE thread_id = ?
            """,
            (raw_metadata, now, thread_id),
        )
        row = conn.execute(
            "SELECT * FROM graph_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    return _graph_thread_row_to_dict(row)
