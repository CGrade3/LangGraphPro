import json
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field
import vtk
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Reader.PostDrive import PostDrive


@tool('UniversalSingleAnalysis')
def UniversalSingleAnalysis(fileName: str) -> str:
    """
    对单个CFD后处理文件进行分析，提取网格和场数据。
    Args:
        fileName (str): CFD后处理文件的路径。
    Returns:
        str: 包含网格和场数据的JSON字符串。
    """
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    cdict = {}
    multiBlockDataSets = []
    multiBlockDataSetAnalyses = MultiBlockDataSetAnalyses()
    # 解析网格，后处理
    postDrive = PostDrive()
    postDrive.readerPostFile([fileName])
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
    cdict['file_message'] = {
        "file_name": fileName,
        "file_type": "CFD_Post_File",
    }

    return json.dumps(cdict, ensure_ascii=False, indent=2)
