"""LangGraph-compatible REST routes backed by the local self-hosted runtime."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server.graph_runtime import get_graph_runtime

router = APIRouter(tags=["langgraph-runtime"])


class AssistantSearchRequest(BaseModel):
    limit: int = 100


class AssistantCreate(BaseModel):
    graph_id: str
    name: str | None = None
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ThreadCreateRequest(BaseModel):
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunRequest(BaseModel):
    assistant_id: str
    input: dict[str, Any] = Field(default_factory=dict)
    stream_mode: list[str] | None = None


class ApprovedToolCall(BaseModel):
    index: int | None = None
    id: str | None = None
    name: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)


class ToolApprovalRequest(BaseModel):
    tool_calls: list[ApprovedToolCall] = Field(default_factory=list)
    stream_mode: list[str] | None = None


@router.get("/ok")
def ok() -> dict[str, bool]:
    return {"ok": True}


@router.get("/info")
def info() -> dict[str, Any]:
    runtime = get_graph_runtime()
    return {
        "name": "embedded-langgraph-runtime",
        "graph_ids": runtime.list_graph_ids(),
        "assistants": runtime.list_assistants(),
    }


@router.post("/assistants/search")
def search_assistants(body: AssistantSearchRequest) -> list[dict[str, Any]]:
    return get_graph_runtime().list_assistants(limit=body.limit)


@router.post("/assistants")
def create_assistant(body: AssistantCreate) -> dict[str, Any]:
    try:
        return get_graph_runtime().create_assistant(
            graph_id=body.graph_id,
            name=body.name,
            description=body.description,
            metadata=body.metadata,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/assistants/{assistant_id}")
def get_assistant(assistant_id: str) -> dict[str, Any]:
    try:
        return get_graph_runtime().get_assistant(assistant_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/threads")
def create_thread(body: ThreadCreateRequest) -> dict[str, Any]:
    return get_graph_runtime().create_thread(metadata=body.metadata)


@router.get("/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    try:
        return get_graph_runtime().get_thread(thread_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/threads/{thread_id}/state")
def get_thread_state(thread_id: str) -> dict[str, Any]:
    try:
        return get_graph_runtime().get_thread_state(thread_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/threads/{thread_id}/history")
def get_thread_history(
    thread_id: str,
    limit: int = Query(default=100, ge=1),
) -> list[dict[str, Any]]:
    try:
        return get_graph_runtime().get_thread_history(thread_id, limit=limit)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/threads/{thread_id}/pending-tool")
def get_pending_tool(thread_id: str) -> dict[str, Any]:
    try:
        return get_graph_runtime().get_pending_tool(thread_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/threads/{thread_id}/runs/wait")
def run_wait(thread_id: str, body: RunRequest) -> dict[str, Any]:
    try:
        return get_graph_runtime().run_wait(
            thread_id=thread_id,
            assistant_id=body.assistant_id,
            input_payload=body.input,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/threads/{thread_id}/runs/stream")
def run_stream(thread_id: str, body: RunRequest) -> StreamingResponse:
    try:
        runtime = get_graph_runtime()
        runtime.get_assistant(body.assistant_id)
        iterator = runtime.stream_run(
            thread_id=thread_id,
            assistant_id=body.assistant_id,
            input_payload=body.input,
            stream_mode=body.stream_mode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return StreamingResponse(
        iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/threads/{thread_id}/tool-approval/stream")
def approve_tool_stream(
    thread_id: str,
    body: ToolApprovalRequest,
) -> StreamingResponse:
    try:
        runtime = get_graph_runtime()
        iterator = runtime.resume_tool_stream(
            thread_id=thread_id,
            approved_tool_calls=[item.model_dump() for item in body.tool_calls],
            stream_mode=body.stream_mode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return StreamingResponse(
        iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
