"""
LangGraph HTTP API client.
Wraps the LangGraph server REST endpoints used by the Qt client.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Generator, Any

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_AGENT_METADATA_PATH = _PROJECT_ROOT / "agent_metadata.json"


class LangGraphClient:
    """Thin wrapper around the LangGraph server HTTP API."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        self._graph_metadata_cache: dict | None = None

    # ──────────────────────────────────────────
    # Connection check
    # ──────────────────────────────────────────

    def ping(self) -> bool:
        """Return True if the server is reachable."""
        try:
            resp = self.session.get(f"{self.base_url}/ok", timeout=5)
            return resp.status_code == 200
        except Exception:
            try:
                # fallback — some builds expose /info
                resp = self.session.get(f"{self.base_url}/info", timeout=5)
                return resp.status_code == 200
            except Exception:
                return False

    # ──────────────────────────────────────────
    # Assistants / agents
    # ──────────────────────────────────────────

    def list_assistants(self, limit: int = 100) -> list[dict]:
        """Return a list of available assistants."""
        try:
            assistants = self._search_assistants(limit)
            assistants = self._ensure_graph_assistants(assistants, limit)
            return self._apply_graph_metadata(assistants)
        except Exception as exc:
            raise RuntimeError(f"Failed to list assistants: {exc}") from exc

    def _search_assistants(self, limit: int = 100) -> list[dict]:
        resp = self.session.post(
            f"{self.base_url}/assistants/search",
            json={"limit": limit},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _list_graph_ids(self) -> list[str]:
        resp = self.session.get(f"{self.base_url}/openapi.json", timeout=self.timeout)
        resp.raise_for_status()
        schema = resp.json()
        graph_id = (
            schema.get("components", {})
            .get("schemas", {})
            .get("AssistantCreate", {})
            .get("properties", {})
            .get("graph_id", {})
        )
        return list(graph_id.get("enum") or [])

    def _ensure_graph_assistants(
        self,
        assistants: list[dict],
        limit: int = 100,
    ) -> list[dict]:
        existing_graphs = {
            a.get("graph_id")
            for a in assistants
            if isinstance(a, dict) and a.get("graph_id")
        }
        created = False
        for graph_id in self._list_graph_ids():
            if graph_id in existing_graphs:
                continue
            meta = self._metadata_for_graph(graph_id)
            description = str(meta.get("description") or "")
            body = {
                "graph_id": graph_id,
                "name": meta.get("name") or graph_id.replace("_", " ").title(),
                "metadata": {"created_by": "qt_client"},
            }
            if description:
                body["description"] = description
                body["metadata"]["description"] = description
            resp = self.session.post(
                f"{self.base_url}/assistants",
                json=body,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            created = True
        if created:
            return self._search_assistants(limit)
        return assistants

    def _load_graph_metadata(self) -> dict:
        if self._graph_metadata_cache is not None:
            return self._graph_metadata_cache
        try:
            with _AGENT_METADATA_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self._graph_metadata_cache = data if isinstance(data, dict) else {}
        except Exception:
            self._graph_metadata_cache = {}
        return self._graph_metadata_cache

    def _metadata_for_graph(self, graph_id: str) -> dict:
        meta = self._load_graph_metadata().get(graph_id, {})
        return meta if isinstance(meta, dict) else {}

    def get_graph_metadata(self, graph_id: str) -> dict:
        """Return local metadata for a graph id, if configured."""
        return dict(self._metadata_for_graph(graph_id))

    def _apply_graph_metadata(self, assistants: list[dict]) -> list[dict]:
        for assistant in assistants:
            if not isinstance(assistant, dict):
                continue
            graph_id = str(assistant.get("graph_id") or "")
            meta = self._metadata_for_graph(graph_id)
            if meta.get("name"):
                assistant["_display_name"] = str(meta["name"])
            if meta.get("description"):
                assistant["_display_description"] = str(meta["description"])
        return assistants

    def get_assistant(self, assistant_id: str) -> dict:
        """Fetch a single assistant by id."""
        try:
            resp = self.session.get(
                f"{self.base_url}/assistants/{assistant_id}",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to get assistant {assistant_id}: {exc}") from exc

    # ──────────────────────────────────────────
    # Threads
    # ──────────────────────────────────────────

    def create_thread(self, metadata: dict | None = None) -> dict:
        """Create a new thread and return its info dict."""
        try:
            body: dict[str, Any] = {}
            if metadata:
                body["metadata"] = metadata
            resp = self.session.post(
                f"{self.base_url}/threads",
                json=body,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Failed to create thread: {exc}") from exc

    def get_thread(self, thread_id: str) -> dict:
        try:
            resp = self.session.get(
                f"{self.base_url}/threads/{thread_id}",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to get thread {thread_id}: {exc}") from exc

    def get_thread_history(
            self,
            thread_id: str,
            limit: int = 100) -> list[dict]:
        """
        Return the state history of a thread as a list of checkpoint dicts.
        Each dict has a 'values' key with the graph state (including 'messages').
        """
        try:
            resp = self.session.get(
                f"{self.base_url}/threads/{thread_id}/history",
                params={"limit": limit},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Failed to get thread history: {exc}") from exc

    def get_thread_state(self, thread_id: str) -> dict:
        """Return the latest state of a thread.

        LangGraph dev can return an empty `/state` payload even when the
        thread snapshot still contains the full message list, so we fall back
        to the thread record when needed.
        """
        state = None
        try:
            resp = self.session.get(
                f"{self.base_url}/threads/{thread_id}/state",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            state = resp.json()
            if get_messages_from_state(state):
                return state
        except Exception:
            state = None

        try:
            thread = self.get_thread(thread_id)
            if get_messages_from_state(thread):
                return thread
            return thread if state is None else state
        except Exception as exc:
            if state is not None:
                return state
            raise RuntimeError(f"Failed to get thread state: {exc}") from exc

    # Runs
    # ──────────────────────────────────────────

    def _build_run_input(
        self,
        user_input: str,
        user_id: int = 0,
        working_folder: str = "",
        user_service_url: str = "",
        attached_files: list[str] | None = None,
        attached_folder: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "changeme": user_input,
            "messages": messages or [{"role": "human", "content": user_input}],
        }
        if user_id:
            payload["user_id"] = user_id
        if working_folder:
            payload["working_folder"] = working_folder
        if user_service_url:
            payload["user_service_url"] = user_service_url
        if attached_files:
            payload["attached_files"] = list(attached_files)
        if attached_folder:
            payload["attached_folder"] = attached_folder
        return payload

    def run_sync(
            self,
            thread_id: str,
            assistant_id: str,
            user_input: str,
            user_id: int = 0,
            working_folder: str = "",
            user_service_url: str = "",
            attached_files: list[str] | None = None,
            attached_folder: str = "",
            messages: list[dict[str, Any]] | None = None) -> dict:
        """
        Run an agent synchronously and return the final state dict.
        Uses the 'changeme' input field that the default graph reads.
        """
        body = {
            "assistant_id": assistant_id,
            "input": self._build_run_input(
                user_input,
                user_id,
                working_folder,
                user_service_url,
                attached_files,
                attached_folder,
                messages,
            ),
        }
        try:
            resp = self.session.post(
                f"{self.base_url}/threads/{thread_id}/runs/wait",
                json=body,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Run failed: {exc}") from exc

    def run_stream(
        self,
        thread_id: str,
        assistant_id: str,
        user_input: str,
        user_id: int = 0,
        working_folder: str = "",
        user_service_url: str = "",
        attached_files: list[str] | None = None,
        attached_folder: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> Generator[dict, None, None]:
        """
        Stream an agent run as Server-Sent Events.
        Yields parsed event dicts: {'event': str, 'data': any}.
        Raises RuntimeError on connection failure.
        """
        body = {
            "assistant_id": assistant_id,
            "input": self._build_run_input(
                user_input,
                user_id,
                working_folder,
                user_service_url,
                attached_files,
                attached_folder,
                messages,
            ),
            "stream_mode": ["messages", "values"],
        }
        try:
            with self.session.post(
                f"{self.base_url}/threads/{thread_id}/runs/stream",
                json=body,
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                event_name = "message"
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    if raw_line.startswith("event:"):
                        event_name = raw_line[len("event:"):].strip()
                    elif raw_line.startswith("data:"):
                        data_str = raw_line[len("data:"):].strip()
                        if data_str == "[DONE]":
                            return
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            data = data_str
                        yield {"event": event_name, "data": data}
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Stream error: {exc}") from exc

    def get_pending_tool(self, thread_id: str) -> dict:
        try:
            resp = self.session.get(
                f"{self.base_url}/threads/{thread_id}/pending-tool",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to get pending tool for thread {thread_id}: {exc}"
            ) from exc

    def approve_tool_stream(
        self,
        thread_id: str,
        tool_calls: list[dict[str, Any]],
        stream_mode: list[str] | None = None,
    ) -> Generator[dict, None, None]:
        body = {
            "tool_calls": tool_calls,
            "stream_mode": stream_mode or ["messages", "values"],
        }
        try:
            with self.session.post(
                f"{self.base_url}/threads/{thread_id}/tool-approval/stream",
                json=body,
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                event_name = "message"
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    if raw_line.startswith("event:"):
                        event_name = raw_line[len("event:"):].strip()
                    elif raw_line.startswith("data:"):
                        data_str = raw_line[len("data:"):].strip()
                        if data_str == "[DONE]":
                            return
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            data = data_str
                        yield {"event": event_name, "data": data}
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Tool approval stream error: {exc}") from exc


# ──────────────────────────────────────────────
# Helpers to extract AI text from stream events
# ──────────────────────────────────────────────

def extract_text_from_event(event: dict) -> str | None:
    """
    Try to pull an AI text chunk from a stream event.
    Returns a string token or None if this event carries no text.
    """
    ev = event.get("event", "")
    data = event.get("data")

    # messages/partial event — data is a list [chunk, metadata]
    if ev == "messages/partial" and isinstance(data, list):
        chunk = data[0] if data else {}
        if isinstance(chunk, dict):
            msg_type = chunk.get("type", chunk.get("role", ""))
            if msg_type in ("tool", "ToolMessage"):
                return None
            content = chunk.get("content", "")
            if isinstance(content, str) and content:
                return content
            # content can also be a list of blocks
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                return "".join(parts) or None
    return None


def get_tool_approval_from_event(event: dict) -> dict | None:
    if event.get("event") != "tool_approval_required":
        return None
    data = event.get("data")
    return data if isinstance(data, dict) else None


def get_workflow_message_from_event(event: dict) -> dict | None:
    if event.get("event") != "workflow_message":
        return None
    data = event.get("data")
    return data if isinstance(data, dict) else None


def get_messages_from_state(state: dict) -> list[dict]:
    """
    Extract the 'messages' list from a LangGraph state dict.
    Each returned dict has keys: role, content.
    """
    messages: list[dict] = []
    raw = state.get("values", state)  # history entries wrap in 'values'
    if isinstance(raw, dict):
        raw_msgs = raw.get("messages", [])
    else:
        raw_msgs = getattr(raw, "messages", []) or []

    def _field(msg, name: str, default=None):
        if isinstance(msg, dict):
            return msg.get(name, default)
        return getattr(msg, name, default)

    def _flatten_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("content") or ""
                else:
                    text = getattr(block, "text", None) or getattr(block, "content", None) or ""
                if text:
                    parts.append(str(text))
            return " ".join(parts)
        if content is None:
            return ""
        return str(content)

    for msg in raw_msgs:
        msg_type = str(_field(msg, "type", _field(msg, "role", "")) or "")
        content = _flatten_content(_field(msg, "content", ""))

        if msg_type in ("human", "HumanMessage", "user", "HumanMessageChunk"):
            messages.append({"role": "user", "content": content})
        elif msg_type in ("ai", "AIMessage", "AIMessageChunk", "assistant"):
            messages.append({"role": "assistant", "content": content})
        elif msg_type in ("tool", "ToolMessage"):
            messages.append({"role": "tool", "content": content})
        elif content:
            # Fall back to a generic assistant bubble when the type is not
            # one of the common LangGraph serializations but content exists.
            messages.append({"role": "assistant", "content": content})
    return messages
