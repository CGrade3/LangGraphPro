"""Threads router — manage conversation records per user."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database.db import (
    add_thread,
    delete_thread,
    get_threads,
    touch_thread,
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
    touch: bool = False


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
    if body.title is not None:
        update_thread_title(thread_id, body.title)
    if body.touch:
        touch_thread(thread_id)
    # Return updated list entry (first match)
    rows = get_threads(user_id)
    for t in rows:
        if t["thread_id"] == thread_id:
            return t
    return {"thread_id": thread_id}


@router.delete("/{thread_id}", status_code=204, summary="Delete a conversation record")
def remove_thread(user_id: int, thread_id: str) -> None:
    delete_thread(thread_id, user_id)
