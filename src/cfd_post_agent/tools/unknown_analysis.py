"""
Fallback analysis for unknown solver types.
Searches the folder for supported file extensions defined in solver_detection.yml,
then loads them via PostDrive (multiple same-extension files → transient).
"""
import json
from collections import defaultdict
from pathlib import Path

import vtk
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Reader.PostDrive import PostDrive


def _load_extensions() -> list[str]:
    try:
        import yaml
    except ImportError:
        raise ImportError("pyyaml is required: pip install pyyaml")
    data = (Path(__file__).resolve().with_name("solver_detection.yml")
            .read_text(encoding="utf-8"))
    return yaml.safe_load(data).get(
        "unknown_fallback", {}).get(
        "extensions", [])


def _find_files(root: Path, extensions: list[str]) -> dict[str, list[Path]]:
    """Recursively find files grouped by extension."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            groups[p.suffix.lower()].append(p)
    return dict(groups)


def _parse_mesh_and_fields(file_paths: list[str]) -> dict:
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    multiBlockDataSets = []
    analyses = MultiBlockDataSetAnalyses()

    postDrive = PostDrive()
    postDrive.readerPostFile(file_paths)
    for i in range(postDrive.getTimeCount()):
        postDrive.SetOutPutByTimeIndex(i)
        multiBlockDataSets.append(postDrive.getOutPut())
        analyses.setMultiBlockDataSets(multiBlockDataSets)
        analyses.Analyse()

    # Mesh
    mesh_data = [
        analyses.getBlockMeshInfo(i) for i in range(
            analyses.getBlockNum())]
    mesh_data.append({
        "zome_name": "overall",
        "vertex_num": analyses.pointnum,
        "cell_num": analyses.cellnum,
        "bounding_box": list(analyses.bounds),
    })

    # Fields
    fields = []
    for name, field in analyses.physicals.items():  # type: str, Physical
        entry = {"field_name": name}
        if field.type == PhysicalType.Scalar:
            entry["field_type"] = "Scalar"
            entry["range"] = {
                "min": field.range.min_value,
                "max": field.range.max_value}
        elif field.type == PhysicalType.Vector:
            entry["field_type"] = "Vector"
            entry["ranges"] = [
                {"min": field.ranges[i].min_value, "max": field.ranges[i].max_value}
                for i in range(3)
            ]
        fields.append(entry)

    return {"mesh_data": mesh_data, "fields": fields}


def UnknownAnalysis(dir_path: str) -> str:
    """
    Fallback analysis: search dir_path for known post-processing file types,
    load them via PostDrive, and return mesh + field data as JSON.

    Multiple files with the same extension are treated as a transient series.
    """
    root = Path(dir_path)
    extensions = _load_extensions()
    groups = _find_files(root, extensions)

    if not groups:
        return json.dumps(
            {"error": f"未找到支持的后处理文件（{', '.join(extensions)}）: {dir_path}"},
            ensure_ascii=False,
        )

    # Pick the extension group with the most files
    best_ext = max(groups, key=lambda e: len(groups[e]))
    file_paths = [str(p) for p in groups[best_ext]]
    simulation_type = "transient" if len(file_paths) > 1 else "steady"

    try:
        result = _parse_mesh_and_fields(file_paths)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)

    result["simulation_type"] = simulation_type
    result['file_message'] = {
        "file_names": file_paths,
        "file_type": "CFD_Post_File",
    }
    return json.dumps(result, ensure_ascii=False, indent=2)
