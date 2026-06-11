import json

import vtk
from PostDrive.Analysis.ForceMomentIntegralStruct import ForceMoment, ForceMomentRes
from PostDrive.Analysis.PostVelocityGradient import PostVelocityGradient, VelocityGradientStruct
from PostDrive.Analysis.IntegrateVariables import IntegrateVariables
from PostDrive.Reader.PostDrive import PostDrive
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Analysis.PostMeshQuality import PostMeshQuality
from langchain_core.tools import tool


@tool('cul_IntegrateVariables')
def cul_IntegrateVariables(
        filename: str,
        is_divide_by_volume: bool = False) -> str:
    """
    对后处理文件计算积分变量,如对Qdot就知道燃烧强度评估，可判断燃烧状态，如wdot反应速率等问题。
    Args:
        filename: 后处理文件路径（必须）。
        is_divide_by_volume: 是否除以体积（可选）。
    Returns:
        JSON字符串数组，有几个时间步，就返回几个包含积分变量计算结果的JSON对象列表。
    """
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    postDrive = PostDrive()
    postDrive.readerPostFile([filename])
    TimeCount = postDrive.getTimeCount()
    returns = []
    for i in range(TimeCount):
        postDrive.SetOutPutByTimeIndex(i)
        resData = postDrive.getOutPut()
        integrateVariables = IntegrateVariables()
        res = integrateVariables.integrate_multiblock(
            multiblock=resData, divide_by_volume=is_divide_by_volume)
        returns.append(res)
        print(f"Time step {i} integration completed. Result:")
        print(res)
    jsonStr = json.dumps(returns, ensure_ascii=False, indent=2)
    return jsonStr
