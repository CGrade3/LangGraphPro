"""Agents router — manage pinned agent slots per user."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from server.database.db import add_user_agent, get_user_agents, remove_user_agent

router = APIRouter(prefix="/users/{user_id}/agents", tags=["agents"])


class AddAgentRequest(BaseModel):
    agent_id: str
    agent_name: str
    description: str = ""


@router.get("", summary="List pinned agent slots for a user")
def list_agents(user_id: int) -> list[dict]:
    return get_user_agents(user_id)


@router.post("", summary="Add an agent slot to the user's personal list")
def add_agent(user_id: int, body: AddAgentRequest) -> dict:
    if not body.agent_id.strip():
        raise HTTPException(status_code=422, detail="agent_id is required.")
    return add_user_agent(
        user_id=user_id,
        agent_id=body.agent_id.strip(),
        agent_name=body.agent_name,
        description=body.description,
    )


@router.delete("/{slot_id}", status_code=204, summary="Remove an agent slot and all its conversations")
def delete_agent(user_id: int, slot_id: int) -> None:
    remove_user_agent(row_id=slot_id, user_id=user_id)
