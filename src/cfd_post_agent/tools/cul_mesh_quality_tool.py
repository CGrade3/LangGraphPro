import json

import vtk
from PostDrive.Analysis.ForceMomentIntegralStruct import ForceMoment, ForceMomentRes
from PostDrive.Analysis.PostVelocityGradient import PostVelocityGradient, VelocityGradientStruct
from PostDrive.Analysis.PostIntegral import PostIntegral
from PostDrive.Reader.PostDrive import PostDrive
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Analysis.PostMeshQuality import PostMeshQuality
from langchain_core.tools import tool


@tool('calculate_mesh_quality')
def CulMeshQuality(filename: str) -> str:
    """
    对后处理文件计算网格质量指标。
    Args:
        filename: 后处理文件路径（必须）。
    """
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    postDrive = PostDrive()
    postDrive.readerPostFile([filename])
    resData = postDrive.getOutPut()
    postMeshQuality = PostMeshQuality()
    res = postMeshQuality.CulMeshQuality(resData)
    jsonStr = json.dumps(res, ensure_ascii=False, indent=2)
    return jsonStr
