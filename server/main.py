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

from server.database.db import init_db, reset_db
from server.routers.auth import router as auth_router
from server.routers.agents import router as agents_router
from server.routers.threads import router as threads_router
from server.routers.users import router as users_router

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
app.include_router(users_router)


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
