"""
HTTP client — replaces the old database/db.py direct-SQLite layer.

All public functions have the **same signatures** as the removed db.py so
that ui/login_window.py and ui/main_window.py need only change their import
line, not their call sites.

The base URL is set once at startup via configure() (called from main.py).

Performance note
----------------
A module-level requests.Session is reused for all calls so that TCP
connections to the local user-service are kept alive and reused, cutting
per-call latency from ~20 ms (new socket) to ~1 ms (reused socket).
"""

from __future__ import annotations

from typing import Optional

import requests

# ── Configuration ──────────────────────────────────────────────────────────

_BASE_URL: str = "http://localhost:8000"
_TIMEOUT: int = 10  # seconds

# Single persistent session — reuses TCP connections (keep-alive)
_SESSION: requests.Session = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})


def configure(base_url: str) -> None:
    """Set the user-service base URL.  Call this once before any other call."""
    global _BASE_URL
    _BASE_URL = base_url.rstrip("/")


def get_base_url() -> str:
    """Return the configured user-service base URL."""
    return _BASE_URL


def _url(path: str) -> str:
    return f"{_BASE_URL}{path}"


def _raise(resp: requests.Response) -> None:
    """Raise a RuntimeError with the server's detail message on non-2xx."""
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(detail)


# ── Auth ───────────────────────────────────────────────────────────────────

def register_user(username: str, password: str) -> dict | None:
    """Register a new account.  Returns user dict or None if name taken."""
    try:
        resp = _SESSION.post(
            _url("/auth/register"),
            json={"username": username, "password": password},
            timeout=_TIMEOUT,
        )
        if resp.status_code == 409:
            return None          # username already taken
        _raise(resp)
        return resp.json()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Cannot reach the user service: {exc}") from exc


def login_user(username: str, password: str) -> dict | None:
    """Validate credentials.  Returns user dict or None if invalid."""
    try:
        resp = _SESSION.post(
            _url("/auth/login"),
            json={"username": username, "password": password},
            timeout=_TIMEOUT,
        )
        if resp.status_code == 401:
            return None          # wrong credentials
        _raise(resp)
        return resp.json()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Cannot reach the user service: {exc}") from exc


# ── Agent slots ────────────────────────────────────────────────────────────

def add_user_agent(
    user_id: int,
    agent_id: str,
    agent_name: str,
    description: str = "",
) -> dict:
    resp = _SESSION.post(
        _url(f"/users/{user_id}/agents"),
        json={"agent_id": agent_id, "agent_name": agent_name, "description": description},
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def get_user_agents(user_id: int) -> list[dict]:
    resp = _SESSION.get(_url(f"/users/{user_id}/agents"), timeout=_TIMEOUT)
    _raise(resp)
    return resp.json()


def remove_user_agent(row_id: int, user_id: int) -> None:
    resp = _SESSION.delete(
        _url(f"/users/{user_id}/agents/{row_id}"),
        timeout=_TIMEOUT,
    )
    _raise(resp)


def list_workflows(user_id: int) -> list[dict]:
    resp = _SESSION.get(_url(f"/users/{user_id}/workflows"), timeout=_TIMEOUT)
    _raise(resp)
    return resp.json()


def create_workflow(
    user_id: int,
    name: str,
    description: str = "",
    definition: dict | None = None,
    pin_to_agents: bool = True,
) -> dict:
    resp = _SESSION.post(
        _url(f"/users/{user_id}/workflows"),
        json={
            "name": name,
            "description": description,
            "definition": definition or {},
            "pin_to_agents": pin_to_agents,
        },
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def get_workflow(user_id: int, workflow_id: str) -> dict:
    resp = _SESSION.get(
        _url(f"/users/{user_id}/workflows/{workflow_id}"),
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def update_workflow(
    user_id: int,
    workflow_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    definition: dict | None = None,
) -> dict:
    payload: dict = {}
    if name is not None:
        payload["name"] = name
    if description is not None:
        payload["description"] = description
    if definition is not None:
        payload["definition"] = definition
    resp = _SESSION.put(
        _url(f"/users/{user_id}/workflows/{workflow_id}"),
        json=payload,
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def delete_workflow(user_id: int, workflow_id: str) -> None:
    resp = _SESSION.delete(
        _url(f"/users/{user_id}/workflows/{workflow_id}"),
        timeout=_TIMEOUT,
    )
    _raise(resp)


# ── User settings ──────────────────────────────────────────────────────────

def get_user_settings(user_id: int) -> dict:
    resp = _SESSION.get(
        _url(f"/users/{user_id}/settings"),
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def update_working_folder(user_id: int, working_folder: str) -> dict:
    resp = _SESSION.patch(
        _url(f"/users/{user_id}/settings"),
        json={"working_folder": working_folder},
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


# ── Threads ────────────────────────────────────────────────────────────────

def add_thread(
    user_id: int,
    thread_id: str,
    agent_id: str,
    user_agent_id: int = 0,
    title: str = "New Conversation",
) -> dict:
    resp = _SESSION.post(
        _url(f"/users/{user_id}/threads"),
        json={
            "thread_id": thread_id,
            "agent_id": agent_id,
            "user_agent_id": user_agent_id,
            "title": title,
        },
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def get_threads(
    user_id: int,
    user_agent_id: Optional[int] = None,
) -> list[dict]:
    params: dict = {}
    if user_agent_id:
        params["user_agent_id"] = user_agent_id
    resp = _SESSION.get(
        _url(f"/users/{user_id}/threads"),
        params=params,
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def update_thread_title(thread_id: str, title: str, user_id: int = 0) -> None:
    """``user_id`` is required to build the URL; stored in the caller's scope."""
    if not user_id:
        return
    resp = _SESSION.patch(
        _url(f"/users/{user_id}/threads/{thread_id}"),
        json={"title": title},
        timeout=_TIMEOUT,
    )
    _raise(resp)


def update_thread_id(thread_id: str, new_thread_id: str, user_id: int = 0) -> dict:
    """Replace the mapped LangGraph thread id for an existing conversation."""
    if not user_id:
        raise RuntimeError("user_id is required.")
    resp = _SESSION.patch(
        _url(f"/users/{user_id}/threads/{thread_id}"),
        json={"new_thread_id": new_thread_id},
        timeout=_TIMEOUT,
    )
    _raise(resp)
    return resp.json()


def touch_thread(thread_id: str, user_id: int = 0) -> None:
    if not user_id:
        return
    resp = _SESSION.patch(
        _url(f"/users/{user_id}/threads/{thread_id}"),
        json={"touch": True},
        timeout=_TIMEOUT,
    )
    _raise(resp)


def get_thread_state_snapshot(user_id: int, thread_id: str) -> dict | None:
    resp = _SESSION.get(
        _url(f"/users/{user_id}/threads/{thread_id}/state"),
        timeout=_TIMEOUT,
    )
    if resp.status_code == 404:
        return None
    _raise(resp)
    return resp.json()


def save_thread_state_snapshot(user_id: int, thread_id: str, state: dict) -> None:
    resp = _SESSION.put(
        _url(f"/users/{user_id}/threads/{thread_id}/state"),
        json={"state": state},
        timeout=_TIMEOUT,
    )
    _raise(resp)


def delete_thread(thread_id: str, user_id: int) -> None:
    resp = _SESSION.delete(
        _url(f"/users/{user_id}/threads/{thread_id}"),
        timeout=_TIMEOUT,
    )
    _raise(resp)
