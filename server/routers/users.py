"""User settings router."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from server.database.db import get_user_settings, update_working_folder

router = APIRouter(prefix="/users/{user_id}/settings", tags=["users"])


class UserSettingsPatch(BaseModel):
    working_folder: str = ""


@router.get("", summary="Get persisted settings for a user")
def get_settings(user_id: int) -> dict:
    settings = get_user_settings(user_id)
    if settings is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return settings


@router.patch("", summary="Update persisted settings for a user")
def patch_settings(user_id: int, body: UserSettingsPatch) -> dict:
    folder = body.working_folder.strip()
    if folder:
        path = Path(folder).expanduser()
        if not path.is_dir():
            raise HTTPException(
                status_code=422,
                detail="working_folder must be an existing directory.",
            )
        folder = str(path.resolve())

    settings = update_working_folder(user_id, folder)
    if settings is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return settings
