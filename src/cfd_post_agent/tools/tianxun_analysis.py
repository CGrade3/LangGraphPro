"""
TianXun (天巽) steady non-structured CFD case analysis.
Project layout:
    <case>/
        <name>.pro/
            prodat.json        ← problem definition (mesh, solver, BCs, fields)
            [other .json]
        <name>.workspace/
            1_output/          ← result files (.plt, residuals, reports)
Returns a structured JSON summary.
"""
import json
import os
import re
from pathlib import Path

import vtk
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, PhysicalType
from PostDrive.Reader.PostDrive import PostDrive

from sim_parse.core.read_office.read_office import read_office


# ── .pro directory ───────────────────────────────────────────────────────

def _parse_prodat(pro_dir: Path) -> dict:
    """Read prodat.json and extract key simulation settings."""
    prodat_path = pro_dir / "prodat.json"
    if not prodat_path.exists():
        return {}
    try:
        raw = json.loads(
            prodat_path.read_text(
                encoding="utf-8",
                errors="replace"))
    except Exception as exc:
        return {"error": str(exc)}

    out: dict = {"source": "prodat.json"}

    for key in ("solver", "Solver", "SOLVER",
                "mesh", "Mesh", "MESH",
                "physics", "Physics",
                "boundary", "BoundaryConditions", "bc",
                "field", "Fields", "initialCondition",
                "control", "Control", "runControl",
                "turbulence", "Turbulence"):
        if key in raw:
            out[key] = raw[key]

    if len(out) == 1:          # nothing matched → return whole dict
        out["prodat"] = raw

    siblings = [
        p.name for p in sorted(
            pro_dir.glob("*.json")) if p.name != "prodat.json"]
    if siblings:
        out["other_json_files"] = siblings

    return out


# ── PostDrive .plt reader ────────────────────────────────────────────────

def _read_plt_fields(multi_block: vtk.vtkMultiBlockDataSet) -> dict:
    """Analyse a combined vtkMultiBlockDataSet and return mesh + field summary."""
    analyses = MultiBlockDataSetAnalyses()
    analyses.setMultiBlockDataSets([multi_block])
    analyses.Analyse()

    mesh_data = [
        analyses.getBlockMeshInfo(i) for i in range(
            analyses.getBlockNum())]
    mesh_data.append({
        "zome_name": "overall",
        "vertex_num": analyses.pointnum,
        "cell_num": analyses.cellnum,
        "bounding_box": list(analyses.bounds),
    })

    fields = []
    for name, field in analyses.physicals.items():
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


# ── 1_output directory scanner ───────────────────────────────────────────

def _max_numbered_plt(output_dir: Path, prefix: str) -> Path | None:
    """Return the .plt file whose stem ends with the largest integer, e.g. bndr-003350.plt."""
    candidates = list(output_dir.glob(f"{prefix}*.plt"))
    if not candidates:
        return None

    def _num(p: Path) -> int:
        m = re.search(r'(\d+)$', p.stem)
        return int(m.group(1)) if m else -1
    return max(candidates, key=_num)


def _parse_one_output(output_dir: Path, solve_type: str = "P") -> dict:
    """
    Scan one 1_output directory:
      1. list all .plt files
      2. call PostDrive to read them and extract mesh + fields
    """
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)

    if solve_type.upper() == "R":
        plt_files = [p for p in [
            _max_numbered_plt(output_dir, "bndr-"),
            _max_numbered_plt(output_dir, "prim-"),
        ] if p]

        MultiBlockDataSet = vtk.vtkMultiBlockDataSet()
        for p in plt_files:
            if p.exists():
                postDrive = PostDrive()
                postDrive.readerPostFile([str(p)])
                block = postDrive.getOutPut()
                cbock: vtk.vtkMultiBlockDataSet = block
                num = cbock.GetNumberOfBlocks()
                outdic: dict[str, vtk.vtkAppendFilter] = {}
                for i in range(num):
                    bc = cbock.GetBlock(i)
                    block_name = cbock.GetMetaData(i).Get(
                        vtk.vtkCompositeDataSet.NAME())
                    if block_name not in outdic:
                        outdic[block_name] = vtk.vtkAppendFilter()
                for i in range(num):
                    bc = cbock.GetBlock(i)
                    block_name = cbock.GetMetaData(i).Get(
                        vtk.vtkCompositeDataSet.NAME())
                    outdic[block_name].AddInputData(bc)
                for key, value in outdic.items():
                    value.Update()
                    ci = MultiBlockDataSet.GetNumberOfBlocks()
                    MultiBlockDataSet.SetBlock(ci, value.GetOutput())
                    MultiBlockDataSet.GetMetaData(ci).Set(
                        vtk.vtkCompositeDataSet.NAME(), key)

        return _read_plt_fields(MultiBlockDataSet)
    else:  # P — unstructured
        plt_files = [p for p in [
            _max_numbered_plt(output_dir, "field_node_")] if p]
        MultiBlockDataSet = vtk.vtkMultiBlockDataSet()
        for p in plt_files:
            if p.exists():
                postDrive = PostDrive()
                postDrive.readerPostFile([str(p)])
                block = postDrive.getOutPut()
                cbock: vtk.vtkMultiBlockDataSet = block
                num = cbock.GetNumberOfBlocks()
                for i in range(num):
                    bc = cbock.GetBlock(i)
                    block_name = cbock.GetMetaData(i).Get(
                        vtk.vtkCompositeDataSet.NAME())
                    ci = MultiBlockDataSet.GetNumberOfBlocks()
                    MultiBlockDataSet.SetBlock(ci, bc)
                    MultiBlockDataSet.GetMetaData(ci).Set(
                        vtk.vtkCompositeDataSet.NAME(), block_name)
        return _read_plt_fields(MultiBlockDataSet)


# ── entry point ──────────────────────────────────────────────────────────

def TianXunAnalysis(dir_path: str) -> str:
    """
    Analyze a TianXun steady non-structured CFD case directory.
    Parses <name>.pro/prodat.json (problem definition) and traverses all
    1_output directories under <name>.workspace, reading .plt files via PostDrive.
    Returns a structured JSON summary.
    """
    root = Path(dir_path)

    # Locate .pro directory
    pro_dirs = sorted(root.glob("*.pro"))
    if not pro_dirs:
        return json.dumps(
            {"error": f"No *.pro directory found in: {dir_path}"}, ensure_ascii=False)

    pro_dir = pro_dirs[0]
    ws_dirs = sorted(root.glob("*.workspace"))
    ws_dir = ws_dirs[0] if ws_dirs else None

    out: dict = {
        "project_name": pro_dir.stem,
        "pro_dir": pro_dir.name,
        "workspace_dir": ws_dir.name if ws_dir else None,
    }

    # Parse prodat.json
    try:
        out["prodat"] = _parse_prodat(pro_dir)
    except Exception as exc:
        out["prodat"] = {"error": str(exc)}

    # Read SolveType: R=结构, P=非结构
    solve_type = "P"
    try:
        prodat_raw = json.loads(
            (pro_dir /
             "prodat.json").read_text(
                encoding="utf-8",
                errors="replace"))
        key = next((k for k in prodat_raw if "solvetype" in k.lower()), None)
        solve_type = str(prodat_raw[key]).upper() if key else "P"
    except Exception:
        pass

    # Parse 1_output inside the workspace
    if ws_dir is not None:
        output_dir = ws_dir / "1_output"
        try:
            out["output"] = _parse_one_output(output_dir, solve_type)
        except Exception as exc:
            out["output"] = {"error": str(exc)}

    folder = Path(__file__).resolve().parent / "ResultDocs" / "tianxun_analysis"
    files = [str(item) for item in folder.iterdir() if item.is_file()] if folder.is_dir() else []
    i = 0
    out['desc_files'] = {}
    for f in files:
        office_content = read_office(f)
        out['desc_files'][f'desc_{i}'] = office_content
        i = i + 1
    return json.dumps(out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    res = TianXunAnalysis(
        r'C:\Users\13054\Desktop\tianxun\cld_struct')
    with open('output.json', 'w', encoding='utf-8') as f:
        json.dump(json.loads(res), f, ensure_ascii=False, indent=4)
