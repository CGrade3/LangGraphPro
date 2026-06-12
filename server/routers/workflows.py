"""Workflow router for user-defined drag-and-drop workflow definitions."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.database.db import (
    add_user_agent,
    create_workflow,
    delete_workflow,
    get_workflow,
    list_workflows,
    update_workflow,
)

router = APIRouter(prefix="/users/{user_id}/workflows", tags=["workflows"])


class WorkflowCreateRequest(BaseModel):
    name: str
    description: str = ""
    definition: dict[str, Any] = Field(default_factory=dict)
    pin_to_agents: bool = True


class WorkflowUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    definition: dict[str, Any] | None = None


@router.get("", summary="List workflows for a user")
def get_workflows(user_id: int) -> list[dict[str, Any]]:
    return list_workflows(user_id)


@router.post("", summary="Create a workflow for a user")
def post_workflow(user_id: int, body: WorkflowCreateRequest) -> dict[str, Any]:
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name is required.")

    workflow_id = f"workflow:{uuid.uuid4().hex}"
    workflow = create_workflow(
        user_id=user_id,
        workflow_id=workflow_id,
        name=name,
        description=body.description,
        definition=body.definition,
    )
    if body.pin_to_agents:
        add_user_agent(
            user_id=user_id,
            agent_id=workflow_id,
            agent_name=name,
            description=body.description,
            item_type="workflow",
            workflow_id=workflow_id,
        )
    return workflow


@router.get("/{workflow_id}", summary="Get one workflow")
def get_one_workflow(user_id: int, workflow_id: str) -> dict[str, Any]:
    workflow = get_workflow(user_id, workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    return workflow


@router.put("/{workflow_id}", summary="Update one workflow")
def put_workflow(
    user_id: int,
    workflow_id: str,
    body: WorkflowUpdateRequest,
) -> dict[str, Any]:
    workflow = update_workflow(
        user_id,
        workflow_id,
        name=body.name,
        description=body.description,
        definition=body.definition,
    )
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    return workflow


@router.delete("/{workflow_id}", status_code=204, summary="Delete one workflow")
def remove_workflow(user_id: int, workflow_id: str) -> None:
    delete_workflow(user_id, workflow_id)
