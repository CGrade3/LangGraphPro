"""Auth router — register & login."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from server.database.db import login_user, register_user

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthRequest(BaseModel):
    username: str
    password: str


@router.post("/register", summary="Register a new user")
def register(body: AuthRequest) -> dict:
    if not body.username.strip() or not body.password:
        raise HTTPException(status_code=422, detail="Username and password are required.")
    if len(body.password) < 4:
        raise HTTPException(status_code=422, detail="Password must be at least 4 characters.")
    user = register_user(body.username.strip(), body.password)
    if user is None:
        raise HTTPException(status_code=409, detail=f'Username "{body.username}" is already taken.')
    return user


@router.post("/login", summary="Login with username and password")
def login(body: AuthRequest) -> dict:
    if not body.username.strip() or not body.password:
        raise HTTPException(status_code=422, detail="Username and password are required.")
    user = login_user(body.username.strip(), body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return user
