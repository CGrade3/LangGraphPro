import json

import vtk
from PostDrive.Analysis.ForceMomentIntegralStruct import ForceMoment, ForceMomentRes
from PostDrive.Analysis.PostVelocityGradient import PostVelocityGradient, VelocityGradientStruct
from PostDrive.Analysis.PostIntegral import PostIntegral
from PostDrive.Reader.PostDrive import PostDrive
from PostDrive.Reader.MultiBlockDataSetAnalyse import MultiBlockDataSetAnalyses, Physical, PhysicalType
from PostDrive.Analysis.PostMeshQuality import PostMeshQuality
from langchain_core.tools import tool


@tool('calculate_aerodynamics')
def calculate_aerodynamics(
        filename: str,
        pressure: str = '',
        density: float = 1.225,
        beta_angle: float = 0.0,
        alpha_angle: float = 0.0,
        velocity: float = 1.0,
        refArea: float = 1.0,
        refLength: float = 1.0,
        flip_normals: bool = True,
        shear_force_x: str = '',
        shear_force_y: str = '',
        shear_force_z: str = '',
        reference_point_x: float = 0.0,
        reference_point_y: float = 0.0,
        reference_point_z: float = 0.0) -> str:
    """
    对后处理文件进行气动力与力,以及升力系数、阻力系数等气动参数计算。

    Args:
        filename:          后处理文件（必须）。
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
    filename = filename.replace('\\', '\\\\')
    vtk.vtkOutputWindow.SetGlobalWarningDisplay(0)

    postDrive = PostDrive()
    postDrive.readerPostFile([filename])
    time_count = postDrive.getTimeCount()
    multiBlockDataSets = []
    for i in range(time_count):
        postDrive.SetOutPutByTimeIndex(i)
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
