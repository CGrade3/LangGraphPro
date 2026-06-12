"""Self-hosted LangGraph runtime exposed through the local FastAPI server."""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import os
import queue
import sqlite3
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from server.database.db import (
    add_graph_thread,
    bind_graph_thread,
    get_graph_thread,
    get_workflow_by_id,
    update_graph_thread_metadata,
)
from qt_client.api.tool_scanner import scan_tools

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LANGGRAPH_CONFIG_PATH = _PROJECT_ROOT / "langgraph.json"
_AGENT_METADATA_PATH = _PROJECT_ROOT / "agent_metadata.json"
_CHECKPOINT_DIR = _PROJECT_ROOT / ".langgraph_api"
_CHECKPOINT_PATH = _CHECKPOINT_DIR / "checkpoints.sqlite"
_WORKFLOW_ASSISTANT_PREFIX = "workflow:"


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
        self._declared_tool_names = self._load_declared_tool_names()
        self._graph_metadata = self._load_graph_metadata()
        self._tool_metadata = self._load_tool_metadata()
        self._tool_registry = self._load_tool_registry()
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
            allowed_names = self._declared_tool_names.get(graph_id, set())
            graph_tools: dict[str, dict[str, Any]] = {}
            for tool_info in scan_tools(str(_PROJECT_ROOT), graph_id=graph_id):
                name = str(tool_info.get("name") or "").strip()
                if not name or (allowed_names and name not in allowed_names):
                    continue
                graph_tools[name] = _json_safe(tool_info)
            result[graph_id] = graph_tools
        return result

    def _load_declared_tool_names(self) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for graph_id, spec in self._graph_specs.items():
            result[graph_id] = self._declared_tool_names_for_spec(spec)
        return result

    def _declared_tool_names_for_spec(self, spec: str) -> set[str]:
        module_path_str, _, _attr_name = spec.partition(":")
        if not module_path_str:
            return set()
        module_path = (_PROJECT_ROOT / module_path_str).resolve()
        try:
            source = module_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(module_path))
        except Exception:
            return set()

        names: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_tool_node = (
                isinstance(func, ast.Name) and func.id == "ToolNode"
            ) or (
                isinstance(func, ast.Attribute) and func.attr == "ToolNode"
            )
            if not is_tool_node or not node.args:
                continue
            first_arg = node.args[0]
            if not isinstance(first_arg, (ast.List, ast.Tuple, ast.Set)):
                continue
            for item in first_arg.elts:
                if isinstance(item, ast.Name):
                    names.add(item.id)
        return names

    def _load_tool_registry(self) -> dict[str, dict[str, Any]]:
        registry: dict[str, dict[str, Any]] = {}
        for graph_id, spec in self._graph_specs.items():
            declared_names = self._declared_tool_names.get(graph_id, set())
            graph_tools: dict[str, Any] = {}
            if not declared_names:
                registry[graph_id] = graph_tools
                continue
            module = self._import_graph_module(graph_id, spec)
            for tool_name in sorted(declared_names):
                value = getattr(module, tool_name, None)
                if value is None or not hasattr(value, "invoke"):
                    continue
                runtime_name = str(getattr(value, "name", "") or tool_name).strip()
                if not runtime_name:
                    continue
                graph_tools[runtime_name] = value
            registry[graph_id] = graph_tools
        return registry

    def _import_graph_module(self, graph_id: str, spec: str) -> Any:
        module_path_str, _, attr_name = spec.partition(":")
        if not module_path_str or not attr_name:
            raise RuntimeError(f"Invalid graph spec for '{graph_id}': {spec}")
        module_path = (_PROJECT_ROOT / module_path_str).resolve()
        module_name = f"server_graph_runtime_{graph_id}"
        cached = sys.modules.get(module_name)
        if cached is not None:
            return cached
        module_spec = importlib.util.spec_from_file_location(module_name, module_path)
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError(f"Could not import graph module '{module_path}'.")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        return module

    def _import_graph_object(self, graph_id: str, spec: str) -> Any:
        _module_path_str, _, attr_name = spec.partition(":")
        module = self._import_graph_module(graph_id, spec)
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

    @staticmethod
    def _is_workflow_assistant_id(assistant_id: str) -> bool:
        return str(assistant_id or "").startswith(_WORKFLOW_ASSISTANT_PREFIX)

    def _workflow_record(self, workflow_id: str) -> AssistantRecord | None:
        workflow = get_workflow_by_id(workflow_id)
        if workflow is None:
            return None
        metadata = {
            "graph_id": workflow_id,
            "type": "workflow",
            "workflow_id": workflow_id,
            "user_id": workflow.get("user_id"),
        }
        return AssistantRecord(
            assistant_id=workflow_id,
            graph_id=workflow_id,
            name=str(workflow.get("name") or workflow_id),
            description=str(workflow.get("description") or ""),
            metadata=metadata,
        )

    def _tool_info_for_graph(
        self,
        graph_id: str,
        tool_name: str,
    ) -> dict[str, Any]:
        return dict(self._tool_metadata.get(graph_id, {}).get(tool_name, {}))

    @staticmethod
    def _workflow_arg_is_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, (list, dict, tuple, set)):
            return len(value) <= 0
        return False

    @staticmethod
    def _normalize_workflow_path(value: str) -> str:
        return str(value or "").strip().replace("\\", "/")

    @staticmethod
    def _workflow_result_payload(value: Any) -> dict[str, Any]:
        candidate = GraphRuntime._maybe_json(value)
        return candidate if isinstance(candidate, dict) else {}

    @staticmethod
    def _workflow_file_candidates(value: Any) -> list[str]:
        payload = GraphRuntime._workflow_result_payload(value)
        file_message = payload.get("file_message")
        if not isinstance(file_message, dict):
            return []
        result: list[str] = []
        single_name = str(file_message.get("file_name") or "").strip()
        if single_name:
            result.append(single_name)
        for item in list(file_message.get("file_names") or []):
            text = str(item or "").strip()
            if text:
                result.append(text)
        deduped: list[str] = []
        seen: set[str] = set()
        for item in result:
            normalized = item.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(normalized)
        return deduped

    def _workflow_context_blocks(self, context: dict[str, Any], state: dict[str, Any]) -> list[str]:
        blocks: list[str] = []
        user_input = str(context.get("user_input") or "").strip()
        if user_input:
            blocks.append(f"Original user request:\n{user_input}")

        last_text = str(context.get("last_text") or "").strip()
        if last_text:
            blocks.append(f"Previous node summary:\n{last_text}")

        last_result = context.get("last_result")
        file_candidates = self._workflow_file_candidates(last_result)
        if file_candidates:
            rendered_files = "\n".join(
                f"- {self._normalize_workflow_path(item)}"
                for item in file_candidates
            )
            blocks.append(
                "Previous node produced these post-processing files:\n"
                f"{rendered_files}"
            )

        payload = self._workflow_result_payload(last_result)
        if payload:
            try:
                rendered_payload = json.dumps(payload, ensure_ascii=False, indent=2)
            except Exception:
                rendered_payload = self._stringify_result(payload)
            if rendered_payload.strip():
                blocks.append(f"Previous node structured result:\n{rendered_payload}")

        attached_folder = str(state.get("attached_folder") or "").strip()
        if attached_folder:
            blocks.append(
                "Attached folder:\n"
                f"{self._normalize_workflow_path(attached_folder)}"
            )

        attached_files = [
            self._normalize_workflow_path(str(item or "").strip())
            for item in list(state.get("attached_files") or [])
            if str(item or "").strip()
        ]
        if attached_files:
            blocks.append(
                "Attached files:\n" + "\n".join(f"- {item}" for item in attached_files)
            )
        return blocks

    def _build_workflow_assistant_prompt(
        self,
        prompt_template: str,
        *,
        context: dict[str, Any],
        state: dict[str, Any],
    ) -> str:
        rendered_template = str(
            self._resolve_workflow_value(prompt_template or "{last_text}", context)
        ).strip()
        blocks = self._workflow_context_blocks(context, state)
        if rendered_template:
            blocks.insert(0, f"Workflow instruction:\n{rendered_template}")
        return "\n\n".join(block for block in blocks if block.strip())

    @staticmethod
    def _is_directory_param(param_name: str) -> bool:
        name = str(param_name or "").strip().lower()
        return any(token in name for token in ("dir", "folder", "directory"))

    @staticmethod
    def _is_path_param(param_name: str) -> bool:
        name = str(param_name or "").strip().lower()
        return any(
            token in name
            for token in (
                "path",
                "file",
                "filename",
                "filepath",
                "dir",
                "folder",
                "directory",
            )
        )

    def _infer_workflow_tool_argument(
        self,
        param_name: str,
        *,
        context: dict[str, Any],
        state: dict[str, Any],
    ) -> Any:
        name = str(param_name or "").strip()
        lowered = name.lower()
        attached_folder = str(state.get("attached_folder") or "").strip()
        attached_files = [
            str(item or "").strip()
            for item in list(state.get("attached_files") or [])
            if str(item or "").strip()
        ]
        last_files = self._workflow_file_candidates(context.get("last_result"))

        if self._is_directory_param(lowered):
            if attached_folder:
                return self._normalize_workflow_path(attached_folder)
            if last_files:
                return self._normalize_workflow_path(os.path.dirname(last_files[0]))
            return None

        if self._is_path_param(lowered):
            if last_files:
                return self._normalize_workflow_path(last_files[0])
            if attached_files:
                return self._normalize_workflow_path(attached_files[0])
            return None

        if lowered == "user_input":
            return str(context.get("user_input") or "")
        if lowered == "last_text":
            return str(context.get("last_text") or "")
        return None

    def _prepare_workflow_tool_args(
        self,
        *,
        graph_id: str,
        tool_name: str,
        args: dict[str, Any],
        context: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        prepared = dict(args or {})
        tool_obj = self._tool_registry.get(graph_id, {}).get(tool_name)
        if tool_obj is None:
            raise KeyError(f"Tool '{tool_name}' not found in graph '{graph_id}'.")

        func = getattr(tool_obj, "func", None)
        if not callable(func):
            return prepared

        signature = inspect.signature(func)
        missing_required: list[str] = []
        for name, param in signature.parameters.items():
            if name == "state":
                continue
            if not self._workflow_arg_is_missing(prepared.get(name)):
                continue
            inferred = self._infer_workflow_tool_argument(
                name,
                context=context,
                state=state,
            )
            if inferred is not None:
                prepared[name] = inferred
                continue
            if param.default is inspect._empty:
                missing_required.append(name)

        if missing_required:
            raise ValueError(
                "Workflow tool "
                f"'{tool_name}' is missing required arguments: {', '.join(missing_required)}. "
                "Provide them in the workflow node config, or attach the needed folder/file "
                "so the runtime can infer the path automatically."
            )
        return prepared

    def list_graph_ids(self) -> list[str]:
        return list(self._graphs.keys())

    def list_assistants(self, limit: int = 100) -> list[dict[str, Any]]:
        records = [record.to_dict() for record in self._assistants.values()]
        return records[: max(limit, 0)]

    def get_assistant(self, assistant_id: str) -> dict[str, Any]:
        record = self._assistants.get(assistant_id)
        if record is None and self._is_workflow_assistant_id(assistant_id):
            record = self._workflow_record(assistant_id)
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

    def _workflow_definition_for_assistant(self, assistant_id: str) -> dict[str, Any]:
        workflow = get_workflow_by_id(assistant_id)
        if workflow is None:
            raise KeyError(f"Workflow '{assistant_id}' not found.")
        return workflow

    def _workflow_thread_state(self, thread_id: str, assistant_id: str = "") -> dict[str, Any]:
        thread = self._ensure_thread(thread_id)
        metadata = dict(thread.get("metadata") or {})
        state = metadata.get("workflow_state") or {}
        values = state.get("values") if isinstance(state, dict) else {}
        if not isinstance(values, dict):
            values = {}
        values.setdefault("messages", [])
        return {
            "thread_id": thread_id,
            "assistant_id": assistant_id or str(thread.get("assistant_id") or ""),
            "graph_id": assistant_id or str(thread.get("graph_id") or ""),
            "values": values,
            "metadata": metadata,
            "config": self._thread_config(thread_id),
            "next": [],
        }

    def _save_workflow_thread_state(
        self,
        thread_id: str,
        *,
        values: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        thread = self._ensure_thread(thread_id)
        metadata = dict(thread.get("metadata") or {})
        workflow_state = {
            "values": _serialize_values(values),
        }
        if extra:
            workflow_state.update(_json_safe(extra))
        metadata["workflow_state"] = workflow_state
        updated = update_graph_thread_metadata(thread_id, metadata)
        if updated is None:
            raise RuntimeError(f"Failed to persist workflow state for '{thread_id}'.")
        return self._workflow_thread_state(thread_id)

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

    @staticmethod
    def _content_as_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item.get("text") or ""))
                elif item is not None:
                    parts.append(str(item))
            return "".join(parts).strip()
        if content is None:
            return ""
        return str(content)

    def _last_assistant_text_from_values(self, values: dict[str, Any]) -> str:
        messages = list(values.get("messages", []) or [])
        for message in reversed(messages):
            serialized = _serialize_message(message)
            if serialized.get("role") == "assistant":
                return self._content_as_text(serialized.get("content"))
        return ""

    @staticmethod
    def _stringify_result(value: Any) -> str:
        if isinstance(value, str):
            return value
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, indent=2)
        return str(value)

    @staticmethod
    def _maybe_json(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return value
        try:
            return json.loads(text)
        except Exception:
            return value

    def _resolve_workflow_value(self, value: Any, context: dict[str, Any]) -> Any:
        if isinstance(value, str):
            try:
                return value.format_map(context)
            except Exception:
                return value
        if isinstance(value, list):
            return [self._resolve_workflow_value(item, context) for item in value]
        if isinstance(value, dict):
            return {
                str(key): self._resolve_workflow_value(item, context)
                for key, item in value.items()
            }
        return value

    @staticmethod
    def _workflow_node_map(definition: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            str(node.get("id") or ""): node
            for node in list(definition.get("nodes") or [])
            if str(node.get("id") or "").strip()
        }

    @staticmethod
    def _workflow_outgoing_edges(
        definition: dict[str, Any],
        source_id: str,
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for edge in list(definition.get("edges") or []):
            if str(edge.get("source") or "") == source_id:
                result.append(edge)
        return result

    @staticmethod
    def _workflow_start_node(definition: dict[str, Any]) -> dict[str, Any]:
        for node in list(definition.get("nodes") or []):
            if str(node.get("type") or "").lower() == "start":
                return node
        raise ValueError("Workflow definition has no start node.")

    @staticmethod
    def _workflow_end_text(context: dict[str, Any], fallback: str = "") -> str:
        last_text = str(context.get("last_text") or "").strip()
        if last_text:
            return last_text
        last_result = context.get("last_result")
        if last_result is not None:
            rendered = GraphRuntime._stringify_result(last_result).strip()
            if rendered:
                return rendered
        return fallback

    def _invoke_workflow_assistant_node(
        self,
        *,
        thread_id: str,
        node_id: str,
        assistant_id: str,
        prompt: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        if self._is_workflow_assistant_id(assistant_id):
            workflow = self._workflow_definition_for_assistant(assistant_id)
            return self._execute_workflow_definition(
                thread_id=f"{thread_id}:{node_id}:{uuid.uuid4().hex[:8]}",
                assistant_id=assistant_id,
                workflow=workflow,
                user_input=prompt,
                state=state,
            )

        assistant = self.get_assistant(assistant_id)
        graph_id = str(assistant.get("graph_id") or "")
        graph = self._graphs.get(graph_id)
        if graph is None:
            raise KeyError(f"Assistant graph '{graph_id}' not found.")
        subthread_id = f"{thread_id}:{node_id}:{uuid.uuid4().hex[:8]}"
        result = graph.invoke(
            {
                "changeme": prompt,
                "messages": [{"role": "human", "content": prompt}],
                "user_id": state.get("user_id", 0),
                "working_folder": state.get("working_folder", ""),
                "user_service_url": state.get("user_service_url", ""),
                "attached_files": state.get("attached_files", []),
                "attached_folder": state.get("attached_folder", ""),
            },
            config={"configurable": {"thread_id": subthread_id}},
        )
        values = _serialize_values(result if isinstance(result, dict) else {})
        return {
            "text": self._last_assistant_text_from_values(values),
            "result": values,
        }

    @staticmethod
    def _workflow_node_message(node: dict[str, Any], text: str) -> dict[str, Any]:
        node_name = str(node.get("name") or node.get("type") or "Node").strip()
        body = str(text or "").strip()
        if node_name and body:
            content = f"**{node_name}**\n\n{body}"
        else:
            content = body or node_name or "Workflow step completed."
        return {
            "role": "assistant",
            "content": content,
            "node_name": node_name,
        }

    def _invoke_workflow_tool_node(
        self,
        *,
        graph_id: str,
        tool_name: str,
        args: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        tool_obj = self._tool_registry.get(graph_id, {}).get(tool_name)
        if tool_obj is None:
            raise KeyError(f"Tool '{tool_name}' not found in graph '{graph_id}'.")

        func = getattr(tool_obj, "func", None)
        if callable(func):
            signature = inspect.signature(func)
            kwargs = dict(args)
            if "state" in signature.parameters:
                kwargs["state"] = state
            raw_result = func(**kwargs)
        else:
            raw_result = tool_obj.invoke(args)
        return {
            "text": self._stringify_result(raw_result),
            "result": self._maybe_json(raw_result),
        }

    def _evaluate_workflow_branch(
        self,
        expression: str,
        context: dict[str, Any],
    ) -> bool:
        safe_locals = {
            "user_input": context.get("user_input", ""),
            "last_text": context.get("last_text", ""),
            "last_result": context.get("last_result"),
            "outputs": context.get("outputs", {}),
            "variables": context.get("variables", {}),
            "contains": lambda a, b: str(b) in str(a),
            "startswith": lambda a, b: str(a).startswith(str(b)),
            "endswith": lambda a, b: str(a).endswith(str(b)),
            "len": len,
        }
        return bool(eval(expression, {"__builtins__": {}}, safe_locals))

    def _execute_workflow_definition(
        self,
        *,
        thread_id: str,
        assistant_id: str,
        workflow: dict[str, Any],
        user_input: str,
        state: dict[str, Any],
        event_callback: Any | None = None,
    ) -> dict[str, Any]:
        definition = dict(workflow.get("definition") or {})
        nodes = self._workflow_node_map(definition)
        start_node = self._workflow_start_node(definition)
        start_id = str(start_node.get("id") or "")
        start_edges = self._workflow_outgoing_edges(definition, start_id)
        if not start_edges:
            raise ValueError("Workflow start node has no outgoing edge.")

        context = {
            "user_input": user_input,
            "last_text": user_input,
            "last_result": user_input,
            "variables": {},
            "outputs": {},
            "step_messages": [{"role": "user", "content": user_input}],
            "thread_id": thread_id,
            "assistant_id": assistant_id,
            "working_folder": state.get("working_folder", ""),
            "attached_files": state.get("attached_files", []),
            "attached_folder": state.get("attached_folder", ""),
        }

        current_id = str(start_edges[0].get("target") or "")
        visited = 0
        while current_id:
            visited += 1
            if visited > 512:
                raise RuntimeError("Workflow exceeded maximum node execution count.")
            node = nodes.get(current_id)
            if node is None:
                raise KeyError(f"Workflow node '{current_id}' not found.")

            node_type = str(node.get("type") or "").strip().lower()
            config = dict(node.get("config") or {})

            if node_type == "end":
                break

            if node_type == "assistant":
                prompt_template = str(config.get("prompt_template") or "{last_text}")
                prompt = self._build_workflow_assistant_prompt(
                    prompt_template,
                    context=context,
                    state=state,
                )
                result = self._invoke_workflow_assistant_node(
                    thread_id=thread_id,
                    node_id=current_id,
                    assistant_id=str(config.get("assistant_id") or ""),
                    prompt=prompt,
                    state=state,
                )
                context["last_text"] = str(result.get("text") or "")
                context["last_result"] = result.get("result")
                context["outputs"][current_id] = result
                step_message = self._workflow_node_message(node, context["last_text"])
                context["step_messages"].append(step_message)
                if callable(event_callback):
                    event_callback(step_message)
                next_edges = self._workflow_outgoing_edges(definition, current_id)
                current_id = str(next_edges[0].get("target") or "") if next_edges else ""
                continue

            if node_type == "tool":
                graph_id = str(config.get("graph_id") or "")
                tool_name = str(config.get("tool_name") or "")
                tool_args = self._resolve_workflow_value(
                    dict(config.get("args") or {}),
                    context,
                )
                if not isinstance(tool_args, dict):
                    raise ValueError(
                        f"Workflow tool node '{current_id}' args must resolve to an object."
                    )
                tool_state = {
                    "user_id": state.get("user_id", 0),
                    "working_folder": state.get("working_folder", ""),
                    "user_service_url": state.get("user_service_url", ""),
                    "attached_files": state.get("attached_files", []),
                    "attached_folder": state.get("attached_folder", ""),
                    "messages": state.get("messages", []),
                }
                tool_args = self._prepare_workflow_tool_args(
                    graph_id=graph_id,
                    tool_name=tool_name,
                    args=tool_args,
                    context=context,
                    state=tool_state,
                )
                result = self._invoke_workflow_tool_node(
                    graph_id=graph_id,
                    tool_name=tool_name,
                    args=tool_args,
                    state=tool_state,
                )
                context["last_text"] = str(result.get("text") or "")
                context["last_result"] = result.get("result")
                context["outputs"][current_id] = result
                next_edges = self._workflow_outgoing_edges(definition, current_id)
                current_id = str(next_edges[0].get("target") or "") if next_edges else ""
                continue

            if node_type == "branch":
                expression = str(config.get("expression") or "False").strip() or "False"
                branch_value = self._evaluate_workflow_branch(expression, context)
                context["outputs"][current_id] = {
                    "text": str(branch_value),
                    "result": branch_value,
                }
                next_id = ""
                for edge in self._workflow_outgoing_edges(definition, current_id):
                    source_port = str(edge.get("source_port") or "").strip().lower()
                    if branch_value and source_port == "true":
                        next_id = str(edge.get("target") or "")
                        break
                    if (not branch_value) and source_port == "false":
                        next_id = str(edge.get("target") or "")
                        break
                if not next_id:
                    next_edges = self._workflow_outgoing_edges(definition, current_id)
                    next_id = str(next_edges[0].get("target") or "") if next_edges else ""
                current_id = next_id
                continue

            raise ValueError(f"Unsupported workflow node type: {node_type}")

        final_text = self._workflow_end_text(context, fallback="Workflow completed.")
        step_messages = list(context.get("step_messages", []) or [])
        assistant_messages = [
            message
            for message in step_messages
            if str(message.get("role") or "").strip().lower() == "assistant"
        ]
        if not assistant_messages:
            step_messages.append({"role": "assistant", "content": final_text})
        values = {"messages": step_messages}
        return {
            "values": values,
            "context": context,
        }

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
        if self._is_workflow_assistant_id(graph_id):
            return self._workflow_thread_state(thread_id, graph_id)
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
        if self._is_workflow_assistant_id(str(thread.get("graph_id") or "")):
            return [self._workflow_thread_state(thread_id, str(thread.get("graph_id") or ""))]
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
            thread = self._ensure_thread(thread_id)
            if self._is_workflow_assistant_id(str(thread.get("graph_id") or "")):
                return {
                    "pending": False,
                    "thread_id": thread_id,
                    "assistant_id": str(thread.get("assistant_id") or ""),
                    "graph_id": str(thread.get("graph_id") or ""),
                    "tool_calls": [],
                }
            return self._current_pending_tool(thread_id)

    def _run_workflow_wait(
        self,
        thread_id: str,
        assistant_id: str,
        input_payload: dict[str, Any],
        event_callback: Any | None = None,
    ) -> dict[str, Any]:
        self._bind_thread_to_assistant(thread_id, assistant_id)
        workflow = self._workflow_definition_for_assistant(assistant_id)
        existing_state = self._workflow_thread_state(thread_id, assistant_id)
        existing_values = _serialize_values(existing_state.get("values", {}))
        existing_messages = list(existing_values.get("messages", []) or [])
        user_input = self._content_as_text(input_payload.get("changeme") or "")
        run_state = dict(input_payload or {})
        run_state["messages"] = existing_messages + [
            {"role": "user", "content": user_input}
        ]
        result = self._execute_workflow_definition(
            thread_id=thread_id,
            assistant_id=assistant_id,
            workflow=workflow,
            user_input=user_input,
            state=run_state,
            event_callback=event_callback,
        )
        next_values = _serialize_values(result.get("values", {}))
        next_values["messages"] = existing_messages + list(
            next_values.get("messages", []) or []
        )
        self._save_workflow_thread_state(
            thread_id,
            values=next_values,
            extra={"context": result.get("context", {})},
        )
        return self._workflow_thread_state(thread_id, assistant_id)

    def _emit_workflow_stream_result(
        self,
        *,
        thread_id: str,
        assistant_id: str,
        input_payload: dict[str, Any],
        events: queue.Queue[str | BaseException | None],
    ) -> None:
        emitted_messages = 0

        def _on_step_message(message: dict[str, Any]) -> None:
            nonlocal emitted_messages
            emitted_messages += 1
            events.put(self._sse("workflow_message", _serialize_message(message)))

        state = self._run_workflow_wait(
            thread_id,
            assistant_id,
            input_payload,
            event_callback=_on_step_message,
        )
        messages = list(state.get("values", {}).get("messages", []) or [])
        assistant_message = messages[-1] if messages else {
            "role": "assistant",
            "content": "Workflow completed.",
        }
        if emitted_messages <= 0:
            events.put(
                self._sse(
                    "messages/partial",
                    [_serialize_message(assistant_message), {}],
                )
            )
        events.put(
            self._sse(
                "values",
                {
                    "thread_id": thread_id,
                    "values": _serialize_values(state.get("values", {})),
                },
            )
        )

    def run_wait(
        self,
        thread_id: str,
        assistant_id: str,
        input_payload: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            if self._is_workflow_assistant_id(assistant_id):
                return self._run_workflow_wait(thread_id, assistant_id, input_payload)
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
                    if self._is_workflow_assistant_id(assistant_id):
                        self._emit_workflow_stream_result(
                            thread_id=thread_id,
                            assistant_id=assistant_id,
                            input_payload=input_payload,
                            events=events,
                        )
                        events.put(self._sse("done", "[DONE]", raw=True))
                        return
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
