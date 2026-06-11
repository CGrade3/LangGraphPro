from __future__ import annotations

import json
import os
import subprocess
import shutil
import urllib.error
import urllib.request
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

DEFAULT_USER_SERVICE_URL = "http://127.0.0.1:8000"


def _cad2fbx_exe() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "depends"
        / "CADReadDll"
        / "CAD2fbx.exe"
    )


def _safe_stem(path: Path) -> str:
    stem = path.stem.strip() or "model"
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    return safe[:80] or "model"


def _stage_root() -> Path:
    root = Path(tempfile.gettempdir()) / "cad_agent_stage"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _user_service_url(state: dict[str, Any]) -> str:
    return str(
        state.get("user_service_url")
        or os.environ.get("USER_SERVICE_URL")
        or DEFAULT_USER_SERVICE_URL
    ).rstrip("/")


def _settings_from_api(user_id: int, user_service_url: str) -> dict | None:
    url = f"{user_service_url}/users/{user_id}/settings"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(
            f"Cannot read user settings from user service: HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach user service at {url}: {exc}"
        ) from exc


def _working_folder_from_state(state: dict[str, Any]) -> Path:
    folder = ""
    user_id = int(state.get("user_id") or 0)
    if user_id:
        settings = _settings_from_api(user_id, _user_service_url(state))
        if settings:
            folder = str(settings.get("working_folder") or "").strip()

    if not folder:
        folder = str(state.get("working_folder") or "").strip()

    if not folder:
        raise ValueError(
            "No working folder configured. Set it in Settings -> Working Folder."
        )

    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Working folder does not exist: {path}")
    return path


@tool("cad_to_fbx_tool")
def cad_to_fbx_tool(
    cad_file: str,
    state: Annotated[dict[str, Any], InjectedState],
) -> str:
    """Convert a CAD file to FBX and return a file_message JSON string.

    Args:
        cad_file: Absolute CAD file path, or a path relative to the user's
            configured working folder.

    Returns:
        JSON string shaped as
        {"file_message": {"file_name": "<absolute .fbx path>", "file_type": "FBX"}}.
    """
    working_folder = _working_folder_from_state(state)

    cad_path = Path(cad_file.strip().strip('"')).expanduser()
    if not cad_path.is_absolute():
        cad_path = working_folder / cad_path
    cad_path = cad_path.resolve()
    if not cad_path.is_file():
        raise ValueError(f"CAD file does not exist: {cad_path}")

    exe = _cad2fbx_exe()
    if not exe.is_file():
        raise FileNotFoundError(f"CAD2fbx.exe not found: {exe}")

    fbx_path = working_folder / f"{_safe_stem(cad_path)}_{uuid.uuid4().hex}.fbx"
    stage_dir = _stage_root() / uuid.uuid4().hex
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_input = stage_dir / f"input{cad_path.suffix or '.cad'}"
    staged_output = stage_dir / "output.fbx"

    try:
        shutil.copy2(cad_path, staged_input)
        cmd = [str(exe), "-i", str(staged_input), "-o", str(staged_output)]
        result = subprocess.run(
            cmd,
            cwd=str(exe.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(f"CAD to FBX conversion failed: {detail}")
        if not staged_output.is_file():
            raise RuntimeError(
                f"CAD to FBX conversion did not create: {staged_output}"
            )
        shutil.copy2(staged_output, fbx_path)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    if not fbx_path.is_file():
        raise RuntimeError(f"CAD to FBX conversion did not create: {fbx_path}")

    return json.dumps(
        {
            "file_message": {
                "file_name": str(fbx_path),
                "file_type": "FBX",
            }
        },
        ensure_ascii=False,
    )
