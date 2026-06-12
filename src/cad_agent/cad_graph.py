from config.LLMConfig import llm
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
    """State for the CAD assistant graph."""

    changeme: str
    user_id: int
    working_folder: str
    user_service_url: str
    attached_files: list[str]
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: State) -> dict:
    """Invoke the configured LLM with the CAD conversion tool bound in."""
    system_message = SystemMessage(
        content=(
            "you are a helpful CAD assistant. When the user asks to convert "
            "a CAD file to FBX, call cad_to_fbx_tool with the CAD file path. "
            "If the user attached files, use the attached full paths from "
            "the user message. For every tool argument that is a file path, "
            "folder path, or working path, always output the path with "
            "forward slashes `/` only. Never use Windows backslashes `\\` in "
            "tool-call arguments."
        )
    )
    user_message = HumanMessage(content=state.get("changeme", ""))
    existing_messages = list(state.get("messages", []))

    response = llm.bind_tools([cad_to_fbx_tool]).invoke(
        [system_message, user_message, *existing_messages]
    )
    return {
        "messages": [response],
        "changeme": state.get("changeme", ""),
        "user_id": state.get("user_id", 0),
        "working_folder": state.get("working_folder", ""),
        "user_service_url": state.get("user_service_url", ""),
        "attached_files": state.get("attached_files", []),
    }


def should_continue(state: State) -> str:
    """Route to the tool node when the model asks to call a tool."""
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END


graph = (
    StateGraph(State) .add_node(
        "model", call_model) .add_node(
        "tools", ToolNode(
            [cad_to_fbx_tool])) .add_edge(
        START, "model") .add_conditional_edges(
        "model", should_continue, {
            "tools": "tools", END: END}) .add_edge(
        "tools", "model") .compile(
        name="CAD Agent"))
