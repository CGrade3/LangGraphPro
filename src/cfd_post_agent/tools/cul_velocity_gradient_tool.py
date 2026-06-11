from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Annotated, Any

import vtk
from PostDrive.Analysis.PostVelocityGradient import PostVelocityGradient, VelocityGradientStruct
from PostDrive.Reader.PostDrive import PostDrive
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

DEFAULT_USER_SERVICE_URL = "http://127.0.0.1:8000"


def _safe_stem(path: Path) -> str:
    stem = path.stem.strip() or "result"
    safe = "".join(
        ch if ch.isalnum() or ch in (
            "-", "_") else "_" for ch in stem)
    return safe[:80] or "result"


def _user_service_url(state: dict[str, Any]) -> str:
    return str(
        state.get("user_service_url")
        or os.environ.get("USER_SERVICE_URL")
        or DEFAULT_USER_SERVICE_URL
    ).rstrip("/")


def _settings_from_api(user_id: int, user_service_url: str) -> dict | None:
    url = f"{user_service_url}/users/{user_id}/settings"
    request = urllib.request.Request(
        url, headers={"Accept": "application/json"})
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
            f"Cannot reach user service at {url}: {exc}") from exc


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


def _resolve_input_file(filename: str, working_folder: Path) -> Path:
    input_path = Path(filename.strip().strip('"')).expanduser()
    if not input_path.is_absolute():
        input_path = working_folder / input_path
    input_path = input_path.resolve()
    if not input_path.is_file():
        raise ValueError(f"Post-processing file does not exist: {input_path}")
    return input_path


def _writer_and_extension(dataset: Any) -> tuple[Any, str]:
    if isinstance(dataset, vtk.vtkMultiBlockDataSet):
        return vtk.vtkXMLMultiBlockDataWriter(), ".vtm"
    if isinstance(dataset, vtk.vtkUnstructuredGrid):
        return vtk.vtkXMLUnstructuredGridWriter(), ".vtu"
    if isinstance(dataset, vtk.vtkPolyData):
        return vtk.vtkXMLPolyDataWriter(), ".vtp"
    if isinstance(dataset, vtk.vtkStructuredGrid):
        return vtk.vtkXMLStructuredGridWriter(), ".vts"
    if isinstance(dataset, vtk.vtkRectilinearGrid):
        return vtk.vtkXMLRectilinearGridWriter(), ".vtr"
    if isinstance(dataset, vtk.vtkImageData):
        return vtk.vtkXMLImageDataWriter(), ".vti"
    raise TypeError(f"Unsupported VTK dataset type: {type(dataset).__name__}")


def _write_dataset(dataset: Any, output_path: Path) -> None:
    writer, _ = _writer_and_extension(dataset)
    if hasattr(writer, "SetInputDataObject"):
        writer.SetInputDataObject(dataset)
    else:
        writer.SetInputData(dataset)
    writer.SetFileName(str(output_path))
    ok = writer.Write()
    if ok != 1 or not output_path.is_file():
        raise RuntimeError(f"Failed to write VTK XML file: {output_path}")


@tool("calculate_velocity_gradient")
def CulVelocityGradient(
    filename: str,
    state: Annotated[dict[str, Any], InjectedState],
    velocity_x: str = "velocity_x",
    velocity_y: str = "velocity_y",
    velocity_z: str = "velocity_z",
    velocity_gradient_switch: bool = True,
    vorticity_switch: bool = False,
    pressure_coefficient_switch: bool = False,
    velocity_amplitude_switch: bool = False,
    sund_speed_switch: bool = False,
    mach_switch: bool = False,
    pressure: str = "Pressure",
    density: str = "Density",
    specific_heat_ratio: float = 1.4,
    result_velocity_gradient: str = "VelocityGradient",
    result_vorticity: str = "Vorticity",
    result_cp: str = "PressureCoefficient",
    result_velocity: str = "Velocity",
    result_sound_speed: str = "SoundSpeed",
    result_mach_number: str = "MachNumber",
    p_inf: float = 101325.0,
    rho_inf: float = 1.225,
    U_inf: float = 50.0,
) -> str:
    """
    Calculate velocity-gradient-related fields and write VTK XML outputs into
    the configured working folder.

    Args:
        filename: Input post-processing file path. Supports absolute paths and
            paths relative to the configured working folder.
        state: LangGraph injected state, used to resolve the working folder.
        velocity_x: Velocity x-component field name .
        velocity_y: Velocity y-component field name.
        velocity_z: Velocity z-component field name.
        velocity_gradient_switch: Whether to compute the velocity-gradient tensor.
        vorticity_switch: Whether to compute vorticity.
        pressure_coefficient_switch: Whether to compute pressure coefficient.
        velocity_amplitude_switch: Whether to compute velocity magnitude.
        sund_speed_switch: Whether to compute local sound speed.
        mach_switch: Whether to compute Mach number.
        pressure: Pressure field name.
        density: Density field name.
        specific_heat_ratio: Specific heat ratio.
        result_velocity_gradient: Output field name for velocity gradient.
        result_vorticity: Output field name for vorticity.
        result_cp: Output field name for pressure coefficient.
        result_velocity: Output field name for velocity magnitude.
        result_sound_speed: Output field name for sound speed.
        result_mach_number: Output field name for Mach number.
        p_inf: Reference pressure.
        rho_inf: Reference density.
        U_inf: Reference velocity.

    Returns:
        JSON string describing generated files. Multiple outputs are returned
        via ``file_message.file_names``.
    """
    del p_inf, rho_inf, U_inf  # kept for schema compatibility with existing prompts
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)

    working_folder = _working_folder_from_state(state)
    input_path = _resolve_input_file(filename, working_folder)
    output_root = working_folder / \
        f"{_safe_stem(input_path)}_velocity_gradient_{uuid.uuid4().hex[:8]}"
    output_root.mkdir(parents=True, exist_ok=True)

    velocity_gradient_struct = VelocityGradientStruct()
    velocity_gradient_struct.velocity_x = velocity_x
    velocity_gradient_struct.velocity_y = velocity_y
    velocity_gradient_struct.velocity_z = velocity_z
    velocity_gradient_struct.pressure = pressure
    velocity_gradient_struct.density = density
    velocity_gradient_struct.specific_heat_ratio = specific_heat_ratio
    velocity_gradient_struct.result_velocity_gradient = result_velocity_gradient
    velocity_gradient_struct.result_vorticity = result_vorticity
    velocity_gradient_struct.result_cp = result_cp
    velocity_gradient_struct.result_velocity = result_velocity
    velocity_gradient_struct.result_sound_speed = result_sound_speed
    velocity_gradient_struct.result_mach_number = result_mach_number
    velocity_gradient_struct.velocity_gradient_switch = velocity_gradient_switch
    velocity_gradient_struct.vorticity_switch = vorticity_switch
    velocity_gradient_struct.pressure_coefficient_switch = pressure_coefficient_switch
    velocity_gradient_struct.velocity_amplitude_switch = velocity_amplitude_switch
    velocity_gradient_struct.sund_speed_switch = sund_speed_switch
    velocity_gradient_struct.mach_switch = mach_switch

    post_drive = PostDrive()
    post_drive.readerPostFile([str(input_path)])
    time_count = post_drive.getTimeCount()

    post_velocity_gradient = PostVelocityGradient()
    output_files: list[str] = []

    for index in range(time_count):
        post_drive.SetOutPutByTimeIndex(index)
        dataset = post_drive.getOutPut()
        post_velocity_gradient.CulVelocityGradient(
            dataset, velocity_gradient_struct)
        _, extension = _writer_and_extension(dataset)
        output_path = output_root / \
            f"{_safe_stem(input_path)}_{index:04d}{extension}"
        _write_dataset(dataset, output_path)
        output_files.append(str(output_path))

    if not output_files:
        raise RuntimeError(
            "Velocity-gradient calculation produced no output files.")

    result: dict[str, Any] = {
        "status": "success",
        "output_dir": str(output_root),
        "output_files": output_files,
        "file_message": {
            "file_type": "CFD_Post_File",
        },
    }
    if len(output_files) == 1:
        result["file_message"]["file_name"] = output_files[0]
    else:
        result["file_message"]["file_names"] = output_files

    return json.dumps(result, ensure_ascii=False, indent=2)
