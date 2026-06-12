"""
LangGraph User Service — FastAPI entry point.

Usage
-----
    cd server
    uvicorn main:app --reload --port 8000

Or from the project root:
    uvicorn server.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import sys

# Ensure the project root is on sys.path so package imports resolve both when
# running from the project root and from the server/ directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from server.database.db import init_db, reset_db
from server.graph_runtime import get_graph_runtime
from server.routers.auth import router as auth_router
from server.routers.agents import router as agents_router
from server.routers.langgraph_runtime import router as langgraph_runtime_router
from server.routers.threads import router as threads_router
from server.routers.users import router as users_router
from server.routers.workflows import router as workflows_router

# ── Bootstrap ──────────────────────────────────────────────────────────────
init_db()
get_graph_runtime()

# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LangGraph User Service",
    description="Manages users, pinned agent slots, and conversation records.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(agents_router)
app.include_router(langgraph_runtime_router)
app.include_router(threads_router)
app.include_router(users_router)
app.include_router(workflows_router)

_logger = logging.getLogger("server.app")


@app.middleware("http")
async def log_unhandled_http_exceptions(request, call_next):
    try:
        return await call_next(request)
    except Exception:
        _logger.exception(
            "Unhandled server exception for %s %s",
            request.method,
            request.url.path,
        )
        raise


def _custom_openapi() -> dict:
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    assistant_schema = (
        schema.setdefault("components", {})
        .setdefault("schemas", {})
        .setdefault("AssistantCreate", {"type": "object", "properties": {}})
    )
    graph_property = (
        assistant_schema.setdefault("properties", {})
        .setdefault("graph_id", {"title": "Graph Id", "type": "string"})
    )
    graph_property["enum"] = get_graph_runtime().list_graph_ids()
    app.openapi_schema = schema
    return schema


app.openapi = _custom_openapi


@app.get("/health", tags=["health"])
def health() -> dict:
    return {"status": "ok"}


@app.post("/admin/reset-db", tags=["admin"], summary="⚠ Drop and recreate all tables")
def admin_reset_db() -> dict:
    """
    Permanently deletes ALL users, agents, and conversations,
    then recreates empty tables.  Use only during development.
    """
    reset_db()
    return {"status": "reset", "message": "Database has been wiped and re-initialised."}
