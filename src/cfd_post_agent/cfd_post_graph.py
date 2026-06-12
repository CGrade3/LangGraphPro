from cfd_post_agent.tools.analysis_cal_example_tool import analysis_cal_example_tool
from cfd_post_agent.tools.calculate_aerodynamics_tool import calculate_aerodynamics
from cfd_post_agent.tools.cul_IntegrateVariables_tool import cul_IntegrateVariables
from cfd_post_agent.tools.cul_mesh_quality_tool import CulMeshQuality
from cfd_post_agent.tools.cul_velocity_gradient_tool import CulVelocityGradient
from cfd_post_agent.tools.descriptive_statistics_tool import cul_DescriptiveStatistics
from config.LLMConfig import llm
from cfd_post_agent.tools.universal_single_analysis_tool import UniversalSingleAnalysis
from cad_agent.tools.cad_to_fbx_tool import cad_to_fbx_tool
from typing import Annotated
from pathlib import Path
import sys

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


class State(TypedDict, total=False):
    """State for the Cfd post assistant graph."""

    changeme: str
    user_id: int
    working_folder: str
    user_service_url: str
    attached_files: list[str]
    attached_folder: str
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: State) -> dict:
    """Invoke the configured LLM with the Cfd post analysis tool bound in."""
    system_message = SystemMessage(
        content=(
            "you are a helpful Cfd post assistant. When the user asks to analyze "
            "a Cfd post file, call UniversalSingleAnalysis with the file path. "
            "If the user attached files, use the attached full paths from "
            "the user message. If the user attached a folder, use that single "
            "folder path when a tool asks for a case folder or directory. "
            "If a later tool requires a post-processing file path such as "
            "`filename` or `fileName`, never pass the case folder path to that "
            "tool. First obtain a real file path. When a folder-level tool "
            "such as `analysis_cal_example_tool` returns "
            "`file_message.file_name`, reuse that exact file path as the input "
            "for later file-based tools. When the result contains "
            "`file_message.file_names`, choose the most relevant file path "
            "from that list and pass a file path, not the folder path. "
            "After UniversalSingleAnalysis returns JSON, do "
            "not repeat the raw JSON. Use it to write a concise Markdown "
            "analysis that summarizes mesh size, zones, available fields, and "
            "important scalar or vector ranges. When the tool JSON contains "
            "regular arrays of objects, key-value records, mesh summaries, or "
            "field min/max ranges, convert them into Markdown tables whenever "
            "a table is clearer than prose. Prefer one compact table for mesh "
            "blocks/zones and one compact table for fields/ranges. Keep units "
            "when they are known or inferable, otherwise use '-'. The UI will "
            "render the file_message separately as a file bubble. For every "
            "tool argument that is a file path, folder path, or working path, "
            "always output the path with forward slashes `/` only. Never use "
            "Windows backslashes `\\` in tool-call arguments."))
    existing_messages = list(state.get("messages", []))
    model_messages = [system_message, *existing_messages]
    if not existing_messages and state.get("changeme"):
        model_messages.append(HumanMessage(content=state.get("changeme", "")))

    response = llm.bind_tools([UniversalSingleAnalysis,
                               analysis_cal_example_tool,
                               calculate_aerodynamics,
                               CulMeshQuality,
                               CulVelocityGradient,
                               cul_IntegrateVariables,
                               cul_DescriptiveStatistics]).invoke(model_messages)
    return {
        "messages": [response],
        "changeme": state.get("changeme", ""),
        "user_id": state.get("user_id", 0),
        "working_folder": state.get("working_folder", ""),
        "user_service_url": state.get("user_service_url", ""),
        "attached_files": state.get("attached_files", []),
        "attached_folder": state.get("attached_folder", ""),
    }


def should_continue(state: State) -> str:
    """Route to the tool node when the model asks to call a tool."""
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END


graph = (StateGraph(State) .add_node("model",
                                     call_model) .add_node("tools",
                                                           ToolNode([UniversalSingleAnalysis,
                                                                     analysis_cal_example_tool,
                                                                     calculate_aerodynamics,
                                                                     CulMeshQuality,
                                                                     CulVelocityGradient,
                                                                     cul_IntegrateVariables,
                                                                     cul_DescriptiveStatistics])) .add_edge(START,
                                                                                                            "model") .add_conditional_edges("model",
                                                                                                                                            should_continue,
                                                                                                                                            {"tools": "tools",
                                                                                                                                             END: END}) .add_edge("tools",
                                                                                                                                                                  "model") .compile(name="cfd post Agent"))
