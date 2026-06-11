import asyncio
from typing import List

from PostDrive.Reader.PostDrive import PostDrive
import json

import json
import os
from pathlib import Path
import re
import sys

from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Reader.PostDrive import PostDrive
import vtk


def getFileValue(fileName):
    with open(fileName, 'r') as f:
        lines = f.readlines()
        last_line = lines[-1].strip()  # strip() 去除换行符
        res = last_line.split()
        return float(res[1])


def AnalysisFluentCas(dirPath: str) -> str:
    """
        fluent加载FluentCas文件夹
        Args:
            dirPath: fluent路径
        Returns 元素为文件的列表
    """
    dirPath = dirPath.replace('\\', '\\\\')
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)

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

    cdict = {'solver_type': 'Fluent',
             'mesh_data': [],
             'fields': [],
             'monitor_datas': []
             }

    casFile = ''
    dat_files = sorted(f for f in files if f.endswith(".dat"))
    if dat_files:
        first_dat = dat_files[0]
        folder_path = os.path.dirname(first_dat)
        basename_without_ext = os.path.splitext(os.path.basename(first_dat))[0]
        # 去掉瞬态数字后缀，如 f-3-00001 -> f-3
        base_name = re.sub(r'-\d+$', '', basename_without_ext)
        candidate = os.path.join(folder_path, base_name + '.cas')
        if os.path.exists(candidate):
            casFile = candidate
        else:
            # 降级：使用文件夹内第一个 .cas 文件
            cas_files = [f for f in files if f.endswith('.cas')]
            if cas_files:
                casFile = cas_files[0]

    # 匹配 name "任意内容" type "任意内容"
    pattern = r'name\s+"([^"]+)"\s+type\s+"([^"]+)"'
    monitors = []
    with open(casFile, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped = line.strip()
            if 'monitor/report-definitions' in stripped:
                # 查找一行中所有的匹配项
                matches = re.findall(pattern, stripped)
                for name_value, type_value in matches:
                    fileObj = {'type': '', 'value_name': '', 'vaule': 0.0}
                    filename = os.path.join(
                        dirPath, name_value + "-rfile.out")
                    fileObj['type'] = type_value
                    fileObj['value_name'] = name_value
                    v = getFileValue(filename)
                    fileObj['vaule'] = v
                    monitors.append(fileObj)
    cdict['monitor_datas'] = monitors
    # 处理网格数据
    multiBlockDataSets = []
    multiBlockDataSetAnalyses = MultiBlockDataSetAnalyses()
    if len(casFile) > 0:
        postDrive = PostDrive()
        postDrive.readerPostFile([casFile])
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

    cdict['file_message'] = {
        "file_name": casFile,
        "file_type": "CFD_Post_File",
    }
    return json.dumps(cdict, ensure_ascii=False, indent=2)
