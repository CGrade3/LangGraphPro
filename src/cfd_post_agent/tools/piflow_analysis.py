import json
import os
from pathlib import Path
import vtk
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Reader.PostDrive import PostDrive

from cfd_post_agent.tools.read_office import read_office


def _parse_force_report(text: str, start_marker: str = '') -> dict:
    """按行解析文本为键值对。

    以 start_marker 所在行（含）为起点，每行以第一个 ':' 分割：
    左边为 key，右边为 value；右边为空则跳过该行。
    """
    lines = text.splitlines()
    if start_marker:
        for i, line in enumerate(lines):
            if start_marker in line:
                lines = lines[i:]
                break
        else:
            lines = []
    result = {}
    for line in lines:
        if ':' not in line:
            continue
        key, _, value = line.partition(':')
        key = key.strip()
        value = value.strip()
        if key and value:
            result[key] = value
    return result


def _parse_cfg(text: str) -> dict:
    """解析 config_yy.cfg：= 分隔键值，% 及其后内容为注释，忽略。"""
    result = {}
    for line in text.splitlines():
        if '%' in line:
            line = line[:line.index('%')]
        line = line.strip()
        if '=' not in line:
            continue
        key, _, value = line.partition('=')
        key = key.strip()
        value = value.strip()
        if key and value:
            result[key] = value
    return result


def _parse_grid_ini(text: str) -> dict:
    """解析 grid.ini：空白分隔键值，排除 ModelName 行。"""
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('ModelName'):
            continue
        parts = line.split()
        if len(parts) >= 2:
            result[parts[0]] = ' '.join(parts[1:])
    return result


_TARGET_FILES = {
    'FlowResult_tecplot.cgns',
    'ForceReport.txt',
    'grid.ini',
    'config_yy.cfg',
}


def PiflowAnalysis(dirPath: str) -> str:
    """解析Piflow后处理文件夹，提取网格、场数据和特定文本文件内容。"""
    dirPath = dirPath.replace('\\', '\\\\')
    root = Path(dirPath)
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    if not root.exists():
        return json.dumps({'error': '文件夹不存在'}, ensure_ascii=False)
    cdict = {}
    found = {}
    for item in root.rglob('*'):
        if item.is_file() and item.name in _TARGET_FILES:
            found[item.name] = str(item.resolve())

    multiBlockDataSets = []
    multiBlockDataSetAnalyses = MultiBlockDataSetAnalyses()
    if "FlowResult_tecplot.cgns" in found:
        # 解析网格，后处理
        postDrive = PostDrive()
        postDrive.readerPostFile([found["FlowResult_tecplot.cgns"]])
        for i in range(postDrive.getTimeCount()):
            postDrive.SetOutPutByTimeIndex(i)
            multiBlockDataSets.append(postDrive.getOutPut())
            multiBlockDataSetAnalyses.setMultiBlockDataSets(
                multiBlockDataSets)
            multiBlockDataSetAnalyses.Analyse()
    # 解析网格
    num = multiBlockDataSetAnalyses.getBlockNum()
    mesh_data = []
    for i in range(num):
        info = multiBlockDataSetAnalyses.getBlockMeshInfo(i)
        mesh_data.append(info)
    overall = {
        'zome_name': 'overall',
        'vertex_num': multiBlockDataSetAnalyses.pointnum,
        'cell_num': multiBlockDataSetAnalyses.cellnum,
        'bounding_box': list(multiBlockDataSetAnalyses.bounds)}
    mesh_data.append(overall)
    cdict['mesh_data'] = mesh_data
    # 解析场
    cdict['fields'] = []
    for key, value in multiBlockDataSetAnalyses.physicals.items():
        fieldOdb = {}
        name = key
        field: Physical = value
        fieldOdb['field_name'] = name
        if field.type == PhysicalType.Scalar:
            fieldOdb['field_type'] = 'Scalar'
            fieldOdb['range'] = {
                'min': field.range.min_value,
                'max': field.range.max_value}
        elif field.type == PhysicalType.Vector:
            fieldOdb['field_type'] = 'Vector'
            fieldOdb['ranges'] = [{'min': field.ranges[0].min_value,
                                   'max': field.ranges[0].max_value
                                   },
                                  {'min': field.ranges[1].min_value,
                                   'max': field.ranges[1].max_value},
                                  {'min': field.ranges[2].min_value,
                                   'max': field.ranges[2].max_value}]
        cdict['fields'].append(fieldOdb)
    cdict['PyflowDict'] = {}
    if "ForceReport.txt" in found:
        text = Path(
            found["ForceReport.txt"]).read_text(
            encoding='utf-8',
            errors='ignore')
        cdict['PyflowDict']['ForceReport'] = _parse_force_report(
            text, '-- Input conditions:')
    if "config_yy.cfg" in found:
        text = Path(
            found["config_yy.cfg"]).read_text(
            encoding='utf-8',
            errors='ignore')
        cdict['PyflowDict']['config_yy'] = _parse_cfg(text)
    if "grid.ini" in found:
        text = Path(
            found["grid.ini"]).read_text(
            encoding='utf-8',
            errors='ignore')
        cdict['PyflowDict']['grid'] = _parse_grid_ini(text)

    cdict['file_message'] = {
        "file_name": found.get("FlowResult_tecplot.cgns"),
        "file_type": "CFD_Post_File",
    }

    folder = Path(__file__).resolve().parent / "ResultDocs" / "piflow_analysis"
    files = [str(item) for item in folder.iterdir() if item.is_file()] if folder.is_dir() else []
    i = 0
    cdict['desc_files'] = {}
    for f in files:
        office_content = read_office(f)
        cdict['desc_files'][f'desc_{i}'] = office_content
        i = i + 1

    return json.dumps(cdict, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    dirPath = r"C:\Users\13054\Desktop\piflow1"
    res = PiflowAnalysis(dirPath)
    print(res)
