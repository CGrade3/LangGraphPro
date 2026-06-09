"""
LangGraph HTTP API client.
Wraps the LangGraph server REST endpoints used by the Qt client.
"""

from __future__ import annotations

import json
from typing import Generator, Any

import requests

DEFAULT_BASE_URL = "http://localhost:2024"


class LangGraphClient:
    """Thin wrapper around the LangGraph server HTTP API."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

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

    def list_assistants(self, limit: int = 20) -> list[dict]:
        """Return a list of available assistants."""
        try:
            resp = self.session.post(
                f"{self.base_url}/assistants/search",
                json={"limit": limit},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Failed to list assistants: {exc}") from exc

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
        """Return the latest state of a thread."""
        try:
            resp = self.session.get(
                f"{self.base_url}/threads/{thread_id}/state",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise RuntimeError(f"Failed to get thread state: {exc}") from exc

    # ──────────────────────────────────────────
    # Runs
    # ──────────────────────────────────────────

    def run_sync(
            self,
            thread_id: str,
            assistant_id: str,
            user_input: str) -> dict:
        """
        Run an agent synchronously and return the final state dict.
        Uses the 'changeme' input field that the default graph reads.
        """
        body = {
            "assistant_id": assistant_id,
            "input": {
                "changeme": user_input,
                "messages": [{"role": "human", "content": user_input}],
            },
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
    ) -> Generator[dict, None, None]:
        """
        Stream an agent run as Server-Sent Events.
        Yields parsed event dicts: {'event': str, 'data': any}.
        Raises RuntimeError on connection failure.
        """
        body = {
            "assistant_id": assistant_id,
            "input": {
                "changeme": user_input,
                "messages": [{"role": "human", "content": user_input}],
            },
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


def get_messages_from_state(state: dict) -> list[dict]:
    """
    Extract the 'messages' list from a LangGraph state dict.
    Each returned dict has keys: role, content.
    """
    messages = []
    raw = state.get("values", state)  # history entries wrap in 'values'
    if isinstance(raw, dict):
        raw_msgs = raw.get("messages", [])
    else:
        raw_msgs = []

    for msg in raw_msgs:
        if not isinstance(msg, dict):
            continue
        msg_type = msg.get("type", msg.get("role", ""))
        content = msg.get("content", "")
        if isinstance(content, list):
            # extract text blocks
            content = " ".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        if msg_type in ("human", "HumanMessage"):
            messages.append({"role": "user", "content": content})
        elif msg_type in ("ai", "AIMessage", "AIMessageChunk"):
            messages.append({"role": "assistant", "content": content})
        elif msg_type in ("tool", "ToolMessage"):
            messages.append({"role": "tool", "content": content})
    return messages
