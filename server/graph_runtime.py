"""Self-hosted LangGraph runtime exposed through the local FastAPI server."""

from __future__ import annotations

import copy
import importlib.util
import json
import queue
import sqlite3
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from server.database.db import add_graph_thread, bind_graph_thread, get_graph_thread
from qt_client.api.tool_scanner import scan_tools

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LANGGRAPH_CONFIG_PATH = _PROJECT_ROOT / "langgraph.json"
_AGENT_METADATA_PATH = _PROJECT_ROOT / "agent_metadata.json"
_CHECKPOINT_DIR = _PROJECT_ROOT / ".langgraph_api"
_CHECKPOINT_PATH = _CHECKPOINT_DIR / "checkpoints.sqlite"


@dataclass(frozen=True)
class AssistantRecord:
    assistant_id: str
    graph_id: str
    name: str
    description: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "assistant_id": self.assistant_id,
            "graph_id": self.graph_id,
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
        }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        data = {
            key: _json_safe(val)
            for key, val in vars(value).items()
            if not key.startswith("_")
        }
        if data:
            return data
    return str(value)


def _content_to_json(content: Any) -> Any:
    if content is None:
        return ""
    if isinstance(content, (str, int, float, bool)):
        return str(content) if not isinstance(content, str) else content
    if isinstance(content, list):
        return [_content_to_json(item) for item in content]
    if isinstance(content, tuple):
        return [_content_to_json(item) for item in content]
    if isinstance(content, dict):
        return {str(k): _content_to_json(v) for k, v in content.items()}
    text = getattr(content, "text", None)
    if text is not None:
        return {"type": "text", "text": str(text)}
    return str(content)


def _message_type(message: Any) -> str:
    raw = ""
    if isinstance(message, dict):
        raw = str(message.get("type") or message.get("role") or "")
    else:
        raw = str(getattr(message, "type", "") or message.__class__.__name__)
    kind = raw.strip().lower()
    if kind in {"human", "humanmessage", "humanmessagechunk", "user"}:
        return "human"
    if kind in {"ai", "aimessage", "aimessagechunk", "assistant"}:
        return "ai"
    if kind in {"tool", "toolmessage", "toolmessagechunk"}:
        return "tool"
    if kind in {"system", "systemmessage", "systemmessagechunk"}:
        return "system"
    return kind or "message"


def _message_role(message_type: str) -> str:
    if message_type == "human":
        return "user"
    if message_type == "ai":
        return "assistant"
    if message_type == "tool":
        return "tool"
    return message_type


def _serialize_message(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        msg_type = _message_type(message)
        content = _content_to_json(message.get("content"))
        data: dict[str, Any] = {
            "type": msg_type,
            "role": _message_role(msg_type),
            "content": content,
        }
        for key in ("id", "name", "tool_calls", "tool_call_id"):
            if key in message and message[key] is not None:
                data[key] = _json_safe(message[key])
        return data

    msg_type = _message_type(message)
    data = {
        "type": msg_type,
        "role": _message_role(msg_type),
        "content": _content_to_json(getattr(message, "content", "")),
    }
    for attr in ("id", "name", "tool_calls", "tool_call_id"):
        value = getattr(message, attr, None)
        if value is not None:
            data[attr] = _json_safe(value)
    return data


def _serialize_values(values: dict[str, Any] | None) -> dict[str, Any]:
    raw = values or {}
    result: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "messages":
            result[key] = [_serialize_message(item) for item in value or []]
        else:
            result[key] = _json_safe(value)
    result.setdefault("messages", [])
    return result


def _serialize_snapshot(snapshot: Any, thread_id: str) -> dict[str, Any]:
    values = _serialize_values(getattr(snapshot, "values", {}) or {})
    config = _json_safe(getattr(snapshot, "config", None) or {})
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    return {
        "thread_id": thread_id,
        "values": values,
        "next": next_nodes,
        "config": config,
        "created_at": getattr(snapshot, "created_at", None),
        "metadata": _json_safe(getattr(snapshot, "metadata", None) or {}),
    }


class GraphRuntime:
    """Loads graphs from langgraph.json and exposes a small runtime registry."""

    def __init__(self) -> None:
        if str(_PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(_PROJECT_ROOT))
        if str(_PROJECT_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(_PROJECT_ROOT / "src"))

        _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except Exception as exc:
            raise RuntimeError(
                "Self-hosted graph server requires 'langgraph-checkpoint-sqlite'. "
                "Install it with: pip install langgraph-checkpoint-sqlite"
            ) from exc

        self._conn = sqlite3.connect(str(_CHECKPOINT_PATH), check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)
        self._checkpointer.setup()
        self._lock = threading.RLock()
        self._assistants: dict[str, AssistantRecord] = {}
        self._graphs: dict[str, Any] = {}
        self._graph_specs = self._load_graph_specs()
        self._graph_metadata = self._load_graph_metadata()
        self._tool_metadata = self._load_tool_metadata()
        self._load_graphs()

    def _load_graph_specs(self) -> dict[str, str]:
        with _LANGGRAPH_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        graphs = data.get("graphs", {})
        if not isinstance(graphs, dict) or not graphs:
            raise RuntimeError("No graphs found in langgraph.json.")
        return {
            str(graph_id): str(spec)
            for graph_id, spec in graphs.items()
            if str(graph_id).strip() and str(spec).strip()
        }

    def _load_graph_metadata(self) -> dict[str, dict[str, Any]]:
        try:
            with _AGENT_METADATA_PATH.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            str(graph_id): meta
            for graph_id, meta in data.items()
            if isinstance(meta, dict)
        }

    def _load_tool_metadata(self) -> dict[str, dict[str, dict[str, Any]]]:
        result: dict[str, dict[str, dict[str, Any]]] = {}
        for graph_id in self._graph_specs:
            graph_tools: dict[str, dict[str, Any]] = {}
            for tool_info in scan_tools(str(_PROJECT_ROOT), graph_id=graph_id):
                name = str(tool_info.get("name") or "").strip()
                if not name:
                    continue
                graph_tools[name] = _json_safe(tool_info)
            result[graph_id] = graph_tools
        return result

    def _import_graph_object(self, graph_id: str, spec: str) -> Any:
        module_path_str, _, attr_name = spec.partition(":")
        if not module_path_str or not attr_name:
            raise RuntimeError(f"Invalid graph spec for '{graph_id}': {spec}")
        module_path = (_PROJECT_ROOT / module_path_str).resolve()
        module_name = f"server_graph_runtime_{graph_id}"
        module_spec = importlib.util.spec_from_file_location(module_name, module_path)
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError(f"Could not import graph module '{module_path}'.")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        try:
            return getattr(module, attr_name)
        except AttributeError as exc:
            raise RuntimeError(
                f"Graph spec '{spec}' does not expose attribute '{attr_name}'."
            ) from exc

    def _load_graphs(self) -> None:
        for graph_id, spec in self._graph_specs.items():
            graph_obj = self._import_graph_object(graph_id, spec)
            builder = getattr(graph_obj, "builder", None)
            if builder is None:
                raise RuntimeError(
                    f"Graph '{graph_id}' does not expose graph.builder; "
                    "cannot attach the shared SQLite checkpointer."
                )
            compiled = builder.compile(
                checkpointer=self._checkpointer,
                name=self._display_name_for_graph(graph_id),
            )
            self._graphs[graph_id] = compiled
            record = AssistantRecord(
                assistant_id=graph_id,
                graph_id=graph_id,
                name=self._display_name_for_graph(graph_id),
                description=self._description_for_graph(graph_id),
                metadata=self._assistant_metadata_for_graph(graph_id),
            )
            self._assistants[record.assistant_id] = record

    def _display_name_for_graph(self, graph_id: str) -> str:
        meta = self._graph_metadata.get(graph_id, {})
        name = str(meta.get("name") or "").strip()
        return name or graph_id.replace("_", " ").title()

    def _description_for_graph(self, graph_id: str) -> str:
        meta = self._graph_metadata.get(graph_id, {})
        return str(meta.get("description") or "").strip()

    def _assistant_metadata_for_graph(self, graph_id: str) -> dict[str, Any]:
        meta = dict(self._graph_metadata.get(graph_id, {}))
        meta.setdefault("graph_id", graph_id)
        return _json_safe(meta)

    def _tool_info_for_graph(
        self,
        graph_id: str,
        tool_name: str,
    ) -> dict[str, Any]:
        return dict(self._tool_metadata.get(graph_id, {}).get(tool_name, {}))

    def list_graph_ids(self) -> list[str]:
        return list(self._graphs.keys())

    def list_assistants(self, limit: int = 100) -> list[dict[str, Any]]:
        records = [record.to_dict() for record in self._assistants.values()]
        return records[: max(limit, 0)]

    def get_assistant(self, assistant_id: str) -> dict[str, Any]:
        record = self._assistants.get(assistant_id)
        if record is None:
            raise KeyError(f"Assistant '{assistant_id}' not found.")
        return record.to_dict()

    def create_assistant(
        self,
        graph_id: str,
        name: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = self._assistants.get(graph_id)
        if record is None:
            raise KeyError(f"Unknown graph_id '{graph_id}'.")
        body = record.to_dict()
        if name:
            body["name"] = name
        if description:
            body["description"] = description
        merged_metadata = dict(body.get("metadata") or {})
        merged_metadata.update(_json_safe(metadata or {}))
        body["metadata"] = merged_metadata
        return body

    def _ensure_thread(self, thread_id: str, metadata: dict[str, Any] | None = None) -> dict:
        row = get_graph_thread(thread_id)
        if row is not None:
            return row
        return add_graph_thread(thread_id=thread_id, metadata=metadata or {})

    def create_thread(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        thread_id = uuid.uuid4().hex
        row = add_graph_thread(thread_id=thread_id, metadata=metadata or {})
        return {
            "thread_id": row["thread_id"],
            "metadata": row["metadata"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "status": "idle",
            "values": {"messages": []},
        }

    def _bind_thread_to_assistant(self, thread_id: str, assistant_id: str) -> tuple[dict, str]:
        thread = self._ensure_thread(thread_id)
        assistant = self.get_assistant(assistant_id)
        graph_id = str(assistant["graph_id"] or "")
        bound_assistant_id = str(thread.get("assistant_id") or "")
        bound_graph_id = str(thread.get("graph_id") or "")
        if bound_assistant_id and bound_assistant_id != assistant_id:
            raise ValueError(
                f"Thread '{thread_id}' is already bound to assistant '{bound_assistant_id}'."
            )
        if bound_graph_id and bound_graph_id != graph_id:
            raise ValueError(
                f"Thread '{thread_id}' is already bound to graph '{bound_graph_id}'."
            )
        updated = bind_graph_thread(thread_id, assistant_id, graph_id)
        if updated is None:
            raise RuntimeError(f"Failed to bind thread '{thread_id}'.")
        return updated, graph_id

    def _graph_for_thread(self, thread_id: str) -> tuple[dict, Any]:
        thread = get_graph_thread(thread_id)
        if thread is None:
            raise KeyError(f"Thread '{thread_id}' not found.")
        graph_id = str(thread.get("graph_id") or "")
        if not graph_id:
            raise ValueError(f"Thread '{thread_id}' is not bound to an assistant yet.")
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise KeyError(f"Graph '{graph_id}' not found.")
        return thread, graph

    def _thread_config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _message_attr(message: Any, name: str, default: Any = None) -> Any:
        if isinstance(message, dict):
            return message.get(name, default)
        return getattr(message, name, default)

    def _pending_tool_from_snapshot(
        self,
        thread: dict[str, Any],
        snapshot: Any,
    ) -> dict[str, Any] | None:
        next_nodes = tuple(getattr(snapshot, "next", ()) or ())
        if "tools" not in next_nodes:
            return None

        values = getattr(snapshot, "values", {}) or {}
        messages = list(values.get("messages", []) or [])
        if not messages:
            return None

        last_message = messages[-1]
        tool_calls = list(self._message_attr(last_message, "tool_calls", []) or [])
        if not tool_calls:
            return None

        graph_id = str(thread.get("graph_id") or "")
        serialized_calls: list[dict[str, Any]] = []
        for index, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                tool_call = _json_safe(tool_call)
            if not isinstance(tool_call, dict):
                continue
            tool_name = str(tool_call.get("name") or "").strip()
            tool_info = self._tool_info_for_graph(graph_id, tool_name)
            serialized_calls.append(
                {
                    "index": index,
                    "id": str(tool_call.get("id") or ""),
                    "name": tool_name,
                    "args": _json_safe(tool_call.get("args") or {}),
                    "description": str(tool_info.get("description") or ""),
                    "full_description": str(tool_info.get("full_description") or ""),
                    "parameters": list(tool_info.get("parameters") or []),
                    "source_file": str(tool_info.get("source_file") or ""),
                }
            )

        if not serialized_calls:
            return None

        return {
            "pending": True,
            "thread_id": str(thread.get("thread_id") or ""),
            "assistant_id": str(thread.get("assistant_id") or ""),
            "graph_id": graph_id,
            "message_id": str(self._message_attr(last_message, "id", "") or ""),
            "tool_calls": serialized_calls,
        }

    def _current_pending_tool(self, thread_id: str) -> dict[str, Any]:
        thread, graph = self._graph_for_thread(thread_id)
        snapshot = graph.get_state(self._thread_config(thread_id))
        pending = self._pending_tool_from_snapshot(thread, snapshot)
        if pending is not None:
            return pending
        return {
            "pending": False,
            "thread_id": thread_id,
            "assistant_id": str(thread.get("assistant_id") or ""),
            "graph_id": str(thread.get("graph_id") or ""),
            "tool_calls": [],
        }

    def _apply_tool_approval(
        self,
        thread_id: str,
        approved_tool_calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        thread, graph = self._graph_for_thread(thread_id)
        snapshot = graph.get_state(self._thread_config(thread_id))
        pending = self._pending_tool_from_snapshot(thread, snapshot)
        if pending is None:
            raise ValueError(f"Thread '{thread_id}' has no pending tool approval.")

        messages = list((getattr(snapshot, "values", {}) or {}).get("messages", []) or [])
        if not messages:
            raise RuntimeError(f"Thread '{thread_id}' has no messages to approve.")
        last_message = messages[-1]
        original_tool_calls = list(self._message_attr(last_message, "tool_calls", []) or [])
        if not original_tool_calls:
            raise RuntimeError(f"Thread '{thread_id}' has no tool calls to approve.")

        approved_by_id = {
            str(item.get("id") or ""): item
            for item in approved_tool_calls
            if isinstance(item, dict)
        }
        approved_by_index = {
            int(item["index"]): item
            for item in approved_tool_calls
            if isinstance(item, dict) and isinstance(item.get("index"), int)
        }

        updated_tool_calls: list[dict[str, Any]] = []
        for index, tool_call in enumerate(original_tool_calls):
            next_call = copy.deepcopy(tool_call if isinstance(tool_call, dict) else _json_safe(tool_call))
            if not isinstance(next_call, dict):
                continue
            approved = approved_by_id.get(str(next_call.get("id") or ""))
            if approved is None:
                approved = approved_by_index.get(index)
            if approved is not None and "args" in approved:
                next_call["args"] = _json_safe(approved.get("args") or {})
            updated_tool_calls.append(next_call)

        if hasattr(last_message, "model_copy"):
            updated_message = last_message.model_copy(update={"tool_calls": updated_tool_calls})
        elif isinstance(last_message, dict):
            updated_message = dict(last_message)
            updated_message["tool_calls"] = updated_tool_calls
        else:
            raise RuntimeError("Unsupported message type for tool approval update.")

        graph.update_state(
            self._thread_config(thread_id),
            {"messages": [updated_message]},
            as_node="model",
        )
        return self._current_pending_tool(thread_id)

    def _emit_graph_stream(
        self,
        *,
        graph: Any,
        thread_id: str,
        input_payload: dict[str, Any] | None,
        events: queue.Queue[str | BaseException | None],
        stream_mode: list[str] | None = None,
        interrupt_before: list[str] | None = None,
    ) -> None:
        modes = stream_mode or ["messages", "values"]
        graph_input = input_payload if input_payload is None else (input_payload or {})
        stream_kwargs = {
            "config": self._thread_config(thread_id),
            "stream_mode": modes,
        }
        if interrupt_before:
            stream_kwargs["interrupt_before"] = interrupt_before

        for mode, payload in graph.stream(graph_input, **stream_kwargs):
            if mode == "messages":
                chunk, metadata = payload
                events.put(
                    self._sse(
                        "messages/partial",
                        [_serialize_message(chunk), _json_safe(metadata)],
                    )
                )
            elif mode == "values":
                events.put(
                    self._sse(
                        "values",
                        {
                            "thread_id": thread_id,
                            "values": _serialize_values(payload),
                        },
                    )
                )
            else:
                events.put(self._sse(mode, _json_safe(payload)))

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        thread = self._ensure_thread(thread_id)
        state = self.get_thread_state(thread_id)
        state.update(
            {
                "metadata": thread["metadata"],
                "assistant_id": thread["assistant_id"],
                "graph_id": thread["graph_id"],
                "created_at": thread["created_at"],
                "updated_at": thread["updated_at"],
                "status": "idle",
            }
        )
        return state

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        thread = self._ensure_thread(thread_id)
        graph_id = str(thread.get("graph_id") or "")
        if not graph_id:
            return {
                "thread_id": thread_id,
                "values": {"messages": []},
                "metadata": thread["metadata"],
                "config": self._thread_config(thread_id),
                "next": [],
            }
        graph = self._graphs[graph_id]
        with self._lock:
            snapshot = graph.get_state(self._thread_config(thread_id))
        data = _serialize_snapshot(snapshot, thread_id)
        data["metadata"] = thread["metadata"]
        data["assistant_id"] = thread["assistant_id"]
        data["graph_id"] = graph_id
        return data

    def get_thread_history(self, thread_id: str, limit: int = 100) -> list[dict[str, Any]]:
        thread = self._ensure_thread(thread_id)
        if not str(thread.get("graph_id") or ""):
            return []
        _, graph = self._graph_for_thread(thread_id)
        with self._lock:
            snapshots = list(
                graph.get_state_history(
                    self._thread_config(thread_id),
                    limit=max(limit, 0) or None,
                )
            )
        history = [_serialize_snapshot(snapshot, thread_id) for snapshot in snapshots]
        for item in history:
            item["metadata"] = thread["metadata"]
            item["assistant_id"] = thread["assistant_id"]
            item["graph_id"] = thread["graph_id"]
        return history

    def get_pending_tool(self, thread_id: str) -> dict[str, Any]:
        with self._lock:
            return self._current_pending_tool(thread_id)

    def run_wait(
        self,
        thread_id: str,
        assistant_id: str,
        input_payload: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            _, graph_id = self._bind_thread_to_assistant(thread_id, assistant_id)
            graph = self._graphs[graph_id]
            graph.invoke(input_payload or {}, config=self._thread_config(thread_id))
            return self.get_thread_state(thread_id)

    def stream_run(
        self,
        thread_id: str,
        assistant_id: str,
        input_payload: dict[str, Any],
        stream_mode: list[str] | None = None,
    ) -> Iterator[str]:
        events: queue.Queue[str | BaseException | None] = queue.Queue()

        def _producer() -> None:
            try:
                with self._lock:
                    _, graph_id = self._bind_thread_to_assistant(thread_id, assistant_id)
                    graph = self._graphs[graph_id]
                    pending = self._current_pending_tool(thread_id)
                    if pending.get("pending"):
                        events.put(self._sse("tool_approval_required", pending))
                    else:
                        self._emit_graph_stream(
                            graph=graph,
                            thread_id=thread_id,
                            input_payload=input_payload,
                            events=events,
                            stream_mode=stream_mode,
                            interrupt_before=["tools"],
                        )
                        pending = self._current_pending_tool(thread_id)
                        if pending.get("pending"):
                            events.put(self._sse("tool_approval_required", pending))
                        else:
                            events.put(self._sse("done", "[DONE]", raw=True))
            except BaseException as exc:
                events.put(exc)
            finally:
                events.put(None)

        threading.Thread(
            target=_producer,
            daemon=True,
            name=f"graph-stream-{thread_id[:8]}",
        ).start()

        while True:
            item = events.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    @staticmethod
    def _sse(event: str, data: Any, raw: bool = False) -> str:
        payload = data if raw else json.dumps(data, ensure_ascii=False)
        return f"event: {event}\ndata: {payload}\n\n"

    def resume_tool_stream(
        self,
        thread_id: str,
        approved_tool_calls: list[dict[str, Any]],
        stream_mode: list[str] | None = None,
    ) -> Iterator[str]:
        events: queue.Queue[str | BaseException | None] = queue.Queue()

        def _producer() -> None:
            try:
                with self._lock:
                    self._apply_tool_approval(thread_id, approved_tool_calls)
                    _, graph = self._graph_for_thread(thread_id)
                    self._emit_graph_stream(
                        graph=graph,
                        thread_id=thread_id,
                        input_payload=None,
                        events=events,
                        stream_mode=stream_mode,
                        interrupt_before=None,
                    )
                    pending = self._current_pending_tool(thread_id)
                    if pending.get("pending"):
                        events.put(self._sse("tool_approval_required", pending))
                    else:
                        events.put(self._sse("done", "[DONE]", raw=True))
            except BaseException as exc:
                events.put(exc)
            finally:
                events.put(None)

        threading.Thread(
            target=_producer,
            daemon=True,
            name=f"graph-resume-{thread_id[:8]}",
        ).start()

        while True:
            item = events.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item


_runtime_lock = threading.Lock()
_runtime: GraphRuntime | None = None


def get_graph_runtime() -> GraphRuntime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = GraphRuntime()
    return _runtime
