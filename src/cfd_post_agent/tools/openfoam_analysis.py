from PostDrive.Reader.PostDrive import PostDrive
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
import json
import os
import re
import sys
from pathlib import Path
from typing import List
import vtk
from PostDrive.Analysis.ForceMomentIntegralStruct import ForceMoment, ForceMomentRes
from PostDrive.Analysis.PostIntegral import PostIntegral

from cfd_post_agent.tools.read_office import read_office

_PRESSURE_FIELD_NAMES = ['p', 'pressure', 'Pressure', 'P']
_VELOCITY_FIELD_NAMES = [
    'U',
    'Velocity',
    'velocity',
    'V',
    'U_x',
    'Velocity_x',
    'velocity_x',
    "V_x"]


def _parse_of_value(content: str, key: str) -> str:
    """从 OpenFOAM 字典文本中提取单行键值，如 'application simpleFoam;'"""
    match = re.search(rf'\b{key}\s+(\S+)\s*;', content)
    return match.group(1) if match else ''


def _detect_transient(system_folder: str) -> bool:
    """通过 fvSchemes 中 ddtSchemes.default 判断是否为瞬态。稳态(steadyState)返回 False，否则返回 True。"""
    fv_schemes_path = os.path.join(system_folder, 'fvSchemes')
    if not os.path.exists(fv_schemes_path):
        return True  # 无法判断，保守地假设为瞬态
    with open(fv_schemes_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    match = re.search(
        r'ddtSchemes\s*\{[^}]*\bdefault\s+(\w+)',
        content,
        re.DOTALL)
    if match:
        return match.group(1).lower() != 'steadystate'
    return True


def _detect_aero(field_names: set) -> tuple[bool, str]:
    """通过场名称推断是否为气动问题：同时存在压力场和速度场则触发力矩计算。"""
    pressure_field = next(
        (f for f in _PRESSURE_FIELD_NAMES if f in field_names), '')
    has_velocity = any(f in field_names for f in _VELOCITY_FIELD_NAMES)
    if pressure_field and has_velocity:
        return True, pressure_field
    return False, ''


def _parse_foam_kv(text: str) -> dict:
    """从 OpenFOAM 字典文件中提取键值对，支持两层 {} 嵌套。"""
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.DOTALL)
    text = re.sub(r'//[^\n]*', ' ', text)
    tokens = re.findall(r'[{}();]|"[^"]*"|[^\s{}();]+', text)
    n = len(tokens)

    def _skip_balanced(i, open_t, close_t):
        depth = 1
        while i < n and depth > 0:
            if tokens[i] == open_t:
                depth += 1
            elif tokens[i] == close_t:
                depth -= 1
            i += 1
        return i

    def _parse_level(i, stop):
        d = {}
        while i < n:
            t = tokens[i]
            if t == stop:
                return d, i + 1
            if t in (';', '(', ')'):
                i += 1
                continue
            if t == '{':
                i = _skip_balanced(i + 1, '{', '}')
                continue
            key = t
            i += 1
            if i >= n or tokens[i] == stop:
                break
            nxt = tokens[i]
            if nxt == '{':
                inner, i = _parse_level(i + 1, '}')
                d[key] = inner
            elif nxt == '(':
                i = _skip_balanced(i + 1, '(', ')')
                if i < n and tokens[i] == ';':
                    i += 1
            elif nxt == ';':
                i += 1
            else:
                vals = []
                while i < n and tokens[i] not in (';', '{', '}', '('):
                    vals.append(tokens[i])
                    i += 1
                if i < n and tokens[i] == '(':
                    i = _skip_balanced(i + 1, '(', ')')
                if i < n and tokens[i] == ';':
                    i += 1
                if vals:
                    d[key] = ' '.join(vals)
        return d, i

    result, _ = _parse_level(0, None)
    result.pop('FoamFile', None)
    return result


def _fill_config(cdict: dict, dirPath):
    OpenfoamDict = cdict['OpenfoamDict']
    folder = Path(str(dirPath))
    if not folder.is_dir():
        return
    for item in folder.iterdir():
        if not item.is_file():
            continue
        try:
            text = item.read_text(encoding='utf-8', errors='ignore')
            OpenfoamDict[item.stem] = _parse_foam_kv(text)
        except Exception:
            pass


def AnalysisOpenfoam(dirPath: str) -> str:
    """
    加载Openfoam文件夹
    Args:
        dirPath: Openfoam算例路径
    Returns:
        包含 solver_type、simulation_type、mesh_data、fields 的字典
    """
    dirPath = dirPath.replace('\\', '\\\\')
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    cdict = {'solver_type': 'Openfoam',
             'simulation_type': '',
             'mesh_data': [],
             'fields': [],
             'OpenfoamDict': {}
             }

    folder = Path(dirPath)

    if not folder.exists():
        res = {"Exceptional_search": "文件夹不存在"}
        return json.dumps(res, ensure_ascii=False, indent=2)

    files = []      # 文件数组
    folders = []    # 文件夹数组

    for item in folder.iterdir():
        if item.is_file():
            files.append(str(item.absolute()))
        elif item.is_dir():
            folders.append(str(item.absolute()))

    multiBlockDataSets = []
    multiBlockDataSetAnalyses = MultiBlockDataSetAnalyses()
    controlDictPath = ''
    system_folder_path = ''
    application = ''
    for folder in folders:
        if os.path.basename(folder) == "system":
            _fill_config(cdict, folder)
            system_folder_path = folder
            cfolder = Path(folder)
            for item in cfolder.iterdir():
                if item.is_file() and item.name == 'controlDict':
                    controlDictPath = str(item.absolute())
                    with open(controlDictPath, 'r', encoding='utf-8', errors='ignore') as f:
                        application = _parse_of_value(f.read(), 'application')
                elif item.is_file() and item.name == 'constant':
                    constantPath = str(item.absolute())
                    polyMeshPath = os.path.join(constantPath, 'polyMesh')
                    if os.path.exists(polyMeshPath):
                        tres = {"Exceptional_search": "未找到网格文件夹，无法提取数据"}
                        return json.dumps(tres, ensure_ascii=False, indent=2)
        if os.path.basename(folder) == "constant":
            _fill_config(cdict, folder)

    is_transient = _detect_transient(
        system_folder_path) if system_folder_path else True
    cdict['simulation_type'] = '瞬态' if is_transient else '稳态'

    postDrive = PostDrive()
    postDrive.readerPostFile([controlDictPath])
    time_count = postDrive.getTimeCount()
    if is_transient:
        for i in range(time_count):
            postDrive.SetOutPutByTimeIndex(i)
            multiBlockDataSets.append(postDrive.getOutPut())
    else:
        last_index = max(time_count - 1, 0)
        postDrive.SetOutPutByTimeIndex(last_index)
        multiBlockDataSets.append(postDrive.getOutPut())
    multiBlockDataSetAnalyses.setMultiBlockDataSets(multiBlockDataSets)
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
    field_names = set()
    for key, value in multiBlockDataSetAnalyses.physicals.items():
        field_names.add(key)
        fieldOdb = {}
        field: Physical = value
        fieldOdb['field_name'] = key
        if field.type == PhysicalType.Scalar:
            fieldOdb['field_type'] = 'Scalar'
            fieldOdb['range'] = {
                'min': field.range.min_value,
                'max': field.range.max_value}
        elif field.type == PhysicalType.Vector:
            fieldOdb['field_type'] = 'Vector'
            fieldOdb['ranges'] = [
                {'min': field.ranges[0].min_value, 'max': field.ranges[0].max_value},
                {'min': field.ranges[1].min_value, 'max': field.ranges[1].max_value},
                {'min': field.ranges[2].min_value, 'max': field.ranges[2].max_value}]
        cdict['fields'].append(fieldOdb)

    # application 名称输出给 Claude，由 Claude 自然语言推断问题类型
    cdict['application'] = application

    folder = Path(__file__).resolve().parent / "ResultDocs" / "openfoam_analysis"
    files = [str(item) for item in folder.iterdir() if item.is_file()] if folder.is_dir() else []
    i = 0
    cdict['desc_files'] = {}
    for f in files:
        office_content = read_office(f)
        cdict['desc_files'][f'desc_{i}'] = office_content
        i = i + 1
    cdict['file_message'] = {
        "file_name": controlDictPath,
        "file_type": "CFD_Post_File",
    }
    return json.dumps(cdict, ensure_ascii=False, indent=2)


def calculate_Openfoam_aerodynamics(
        dirPath: str,
        pressure='',
        density=1.225,
        beta_angle=0.0,
        alpha_angle=0.0,
        velocity=1.0,
        refArea=1.0,
        refLength=1.0,
        flip_normals=True,
        shear_force_x='',
        shear_force_y='',
        shear_force_z='',
        reference_point_x=0.0,
        reference_point_y=0.0,
        reference_point_z=0.0) -> str:
    """
    对 OpenFOAM 算例文件夹积分计算气动力与力矩计算。

    Args:
        dirPath:           算例文件夹路径（必须）。
        pressure:          压力场名称（必须），如 'p'、'Pressure'；默认自动检测。
        density:           来流密度，kg/m³，默认 1.225。
        beta_angle:        侧滑角，°，默认 0.0（非必须）。
        alpha_angle:       攻角，°，默认 0.0（非必须）。
        velocity:          来流速度，m/s，默认 1.0。
        refArea:           参考面积，m²，默认 1.0。
        refLength:         参考长度，m，默认 1.0。
        flip_normals:      法向量取反开关，默认 True。后处理数据法向量通常指向固体侧，
                           需取反才与积分方向一致。
        shear_force_x:     x 方向剪切力场名称（计算粘性力时必须）。
        shear_force_y:     y 方向剪切力场名称（计算粘性力时必须）。
        shear_force_z:     z 方向剪切力场名称（计算粘性力时必须）。
        reference_point_x: 力矩参考点 x 坐标，默认 0.0（非必须）。
        reference_point_y: 力矩参考点 y 坐标，默认 0.0（非必须）。
        reference_point_z: 力矩参考点 z 坐标，默认 0.0（非必须）。

    Returns:
        JSON 字符串，包含各方向力分量、力矩分量及气动系数（Cl、Cd 等）。
    """
    dirPath = dirPath.replace('\\', '\\\\')
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)

    folder = Path(dirPath)

    if not folder.exists():
        tres = {"Exceptional_search": "文件夹不存在"}
        return json.dumps(tres, ensure_ascii=False, indent=2)

    files = []      # 文件数组
    folders = []    # 文件夹数组

    for item in folder.iterdir():
        if item.is_file():
            files.append(str(item.absolute()))
        elif item.is_dir():
            folders.append(str(item.absolute()))

    multiBlockDataSets = []
    controlDictPath = ''
    system_folder_path = ''
    for folder in folders:
        if os.path.basename(folder) == "system":
            system_folder_path = folder
            cfolder = Path(folder)
            for item in cfolder.iterdir():
                if item.is_file() and item.name == 'controlDict':
                    controlDictPath = str(item.absolute())
                    with open(controlDictPath, 'r', encoding='utf-8', errors='ignore') as f:
                        application = _parse_of_value(f.read(), 'application')
                elif item.is_file() and item.name == 'constant':
                    constantPath = str(item.absolute())
                    polyMeshPath = os.path.join(constantPath, 'polyMesh')
                    if os.path.exists(polyMeshPath):
                        tres = {"Exceptional_search": "未找到网格文件夹，无法提取数据"}
                        return json.dumps(tres, ensure_ascii=False, indent=2)

    is_transient = _detect_transient(
        system_folder_path) if system_folder_path else True

    postDrive = PostDrive()
    postDrive.readerPostFile([controlDictPath])
    time_count = postDrive.getTimeCount()
    if is_transient:
        for i in range(time_count):
            postDrive.SetOutPutByTimeIndex(i)
            multiBlockDataSets.append(postDrive.getOutPut())
    else:
        last_index = max(time_count - 1, 0)
        postDrive.SetOutPutByTimeIndex(last_index)
        multiBlockDataSets.append(postDrive.getOutPut())

    postIntegral = PostIntegral()
    results = []
    forceMoment = ForceMoment()
    forceMoment.pressure = pressure
    forceMoment.reference_point_x = reference_point_x
    forceMoment.reference_point_y = reference_point_y
    forceMoment.reference_point_z = reference_point_z
    forceMoment.shear_force_x = shear_force_x
    forceMoment.shear_force_y = shear_force_y
    forceMoment.shear_force_z = shear_force_z
    forceMoment.flip_normals = flip_normals
    forceMoment.alpha_angle = alpha_angle
    forceMoment.beta_angle = beta_angle
    forceMoment.density = density
    forceMoment.velocity = velocity
    forceMoment.refArea = refArea
    forceMoment.refLength = refLength
    for dataset in multiBlockDataSets:
        try:
            res: ForceMomentRes = postIntegral.forceMomentIntegtal(
                dataset, forceMoment, '')
            data = {'force_x': res.force_x,
                    'force_y': res.force_y,
                    'force_z': res.force_z,
                    'moment_x': res.moment_x,
                    'moment_y': res.moment_y,
                    'moment_z': res.moment_z,
                    'lift_coefficient': res.lift_coefficient,
                    'drag_coefficient': res.drag_coefficient,
                    'side_force_coefficient': res.side_force_coefficient}
            results.append(data)
        except Exception as e:
            results.append({'error': str(e)})
    return json.dumps(results, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    dirPath = r"C:\Users\13054\Desktop\DLR_A_combustion\DLR_A_cavity"
    res = AnalysisOpenfoam(dirPath)
    print(res)
