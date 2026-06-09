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

import sys
import os

# Ensure the server/ directory is on sys.path so routers can import database.db
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database.db import init_db, reset_db
from routers.auth import router as auth_router
from routers.agents import router as agents_router
from routers.threads import router as threads_router

# ── Bootstrap ──────────────────────────────────────────────────────────────
init_db()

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
app.include_router(threads_router)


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
