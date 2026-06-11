from typing import Annotated

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agent.tools.tool1 import get_weather
from config.LLMConfig import llm


class State(TypedDict, total=False):
    """State for the weather assistant graph."""

    changeme: str
    user_id: int
    working_folder: str
    user_service_url: str
    attached_files: list[str]
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: State) -> dict:
    """Invoke the configured LLM with the weather tool bound in."""
    system_message = SystemMessage(
        content="you are a helpful assistant that provides weather information"
    )
    user_message = HumanMessage(content=state.get("changeme", ""))
    existing_messages = list(state.get("messages", []))

    response = llm.bind_tools([get_weather]).invoke(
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
                [get_weather])) .add_edge(
                    START, "model") .add_conditional_edges(
                        "model", should_continue, {
                            "tools": "tools", END: END}) .add_edge(
                                "tools", "model") .compile(
                                    name="Weather Agent"))
