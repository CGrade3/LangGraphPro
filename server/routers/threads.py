"""Threads router — manage conversation records per user."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from server.database.db import (
    add_thread,
    delete_thread,
    get_thread_state_snapshot,
    get_threads,
    save_thread_state_snapshot,
    touch_thread,
    update_thread_id,
    update_thread_title,
)

router = APIRouter(prefix="/users/{user_id}/threads", tags=["threads"])


class AddThreadRequest(BaseModel):
    thread_id: str
    agent_id: str
    user_agent_id: int = 0
    title: str = "New Conversation"


class PatchThreadRequest(BaseModel):
    title: Optional[str] = None
    new_thread_id: Optional[str] = None
    touch: bool = False


class ThreadStateRequest(BaseModel):
    state: dict


@router.get("", summary="List conversations for a user (optionally filtered by slot)")
def list_threads(user_id: int, user_agent_id: Optional[int] = None) -> list[dict]:
    return get_threads(user_id, user_agent_id)


@router.post("", summary="Record a new conversation thread")
def create_thread(user_id: int, body: AddThreadRequest) -> dict:
    if not body.thread_id.strip():
        raise HTTPException(status_code=422, detail="thread_id is required.")
    return add_thread(
        user_id=user_id,
        thread_id=body.thread_id,
        agent_id=body.agent_id,
        user_agent_id=body.user_agent_id,
        title=body.title,
    )


@router.patch("/{thread_id}", summary="Update thread title or touch timestamp")
def patch_thread(user_id: int, thread_id: str, body: PatchThreadRequest) -> dict:
    effective_thread_id = thread_id
    if body.new_thread_id is not None:
        if not body.new_thread_id.strip():
            raise HTTPException(status_code=422, detail="new_thread_id is required.")
        row = update_thread_id(thread_id, body.new_thread_id, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Thread not found.")
        effective_thread_id = body.new_thread_id
    if body.title is not None:
        update_thread_title(effective_thread_id, body.title)
    if body.touch:
        touch_thread(effective_thread_id)
    # Return updated list entry (first match)
    rows = get_threads(user_id)
    for t in rows:
        if t["thread_id"] == effective_thread_id:
            return t
    return {"thread_id": effective_thread_id}


@router.get("/{thread_id}/state", summary="Get persisted thread state snapshot")
def get_thread_state(user_id: int, thread_id: str) -> dict:
    state = get_thread_state_snapshot(thread_id, user_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Thread state not found.")
    return state


@router.put("/{thread_id}/state", summary="Persist thread state snapshot")
def save_thread_state(user_id: int, thread_id: str, body: ThreadStateRequest) -> dict:
    row = save_thread_state_snapshot(thread_id, user_id, body.state)
    if row is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"status": "ok"}


@router.delete("/{thread_id}", status_code=204, summary="Delete a conversation record")
def remove_thread(user_id: int, thread_id: str) -> None:
    delete_thread(thread_id, user_id)
