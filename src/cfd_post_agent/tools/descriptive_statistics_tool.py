import json

import vtk
from PostDrive.Analysis.ForceMomentIntegralStruct import ForceMoment, ForceMomentRes
from PostDrive.Analysis.PostVelocityGradient import PostVelocityGradient, VelocityGradientStruct
from PostDrive.Analysis.IntegrateVariables import IntegrateVariables
from PostDrive.Reader.PostDrive import PostDrive
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Analysis.DescriptiveStatistics import DescriptiveStatistics
from langchain_core.tools import tool


@tool('cul_DescriptiveStatistics')
def cul_DescriptiveStatistics(
        filename: str) -> str:
    """
    对后处理文件计算描述性统计量，如均值、方差等。
    Args:
        filename: 后处理文件路径（必须）。
        is_divide_by_volume: 是否除以体积（可选）。
    Returns:
        JSON字符串数组，有几个时间步，就返回几个包含描述性统计量的JSON对象列表。
    """
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)
    postDrive = PostDrive()
    postDrive.readerPostFile([filename])
    TimeCount = postDrive.getTimeCount()
    returns = []
    for i in range(TimeCount):
        postDrive.SetOutPutByTimeIndex(i)
        resData = postDrive.getOutPut()
        descriptiveStatistics = DescriptiveStatistics()
        res = descriptiveStatistics.compute_multiblock(multiblock=resData)
        returns.append(res)
    jsonStr = json.dumps(returns, ensure_ascii=False, indent=2)
    return jsonStr
