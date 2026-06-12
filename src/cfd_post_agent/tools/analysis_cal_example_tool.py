"""
Unified analysis entry point.
Detects the solver type and dispatches to the appropriate analysis function.
"""
import json

from cfd_post_agent.tools.analysis_fluent_cas import AnalysisFluentCas
from cfd_post_agent.tools.check_solvers import detect_solver
from cfd_post_agent.tools.openfoam_analysis import AnalysisOpenfoam
from cfd_post_agent.tools.piflow_analysis import PiflowAnalysis
# from cfd_post_agent.tools.tianxing_analysis import TianXingAnalysis
# from cfd_post_agent.tools.tianxun_analysis import TianXunAnalysis
from cfd_post_agent.tools.unknown_analysis import UnknownAnalysis
from langchain_core.tools import tool
from pydantic import BaseModel, Field

_DISPATCH = {
    "OpenFOAM": AnalysisOpenfoam,
    "Fluent": AnalysisFluentCas,
    "PiFlow": PiflowAnalysis,
    # "TianXing": TianXingAnalysis,
    # "TianXun": TianXunAnalysis,
    "Unknown": UnknownAnalysis,
}


@tool('analysis_cal_example_tool')
def analysis_cal_example_tool(dir_path: str) -> str:
    """
    Auto-detect CFD solver type from folder structure and run the matching analysis.
    args:
        dir_path: Path to the CFD result folder, not a single post-processing file.

    Returns JSON string with solver_type prepended to the analysis result.
    The returned JSON may include ``file_message.file_name`` or
    ``file_message.file_names``. Later tools that require a post-processing
    file path should use that returned file path instead of reusing ``dir_path``.
    """
    solver_type = detect_solver(dir_path)

    fn = _DISPATCH.get(solver_type, UnknownAnalysis)

    result = fn(dir_path)

    # Inject solver_type into the returned JSON
    try:
        data = json.loads(result)
        data["solver_type"] = solver_type
        return json.dumps(data, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return result
