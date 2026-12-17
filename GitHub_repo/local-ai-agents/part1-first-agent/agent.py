"""Your first local AI agent: LangGraph + Ollama (Part 1).

Setup:
    ollama pull llama3.1
    pip install langgraph langchain-ollama
Run:
    python agent.py
"""
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# 1. A tool the agent can call (fake sensor data for the demo)
@tool
def get_machine_status(machine_id: str) -> str:
    """Return the latest sensor readings for a machine, e.g. 'pump-01'."""
    readings = {
        "pump-01": "temperature 92 C (limit 80 C), vibration 7.1 mm/s (limit 4.5 mm/s)",
        "pump-02": "temperature 61 C, vibration 2.3 mm/s, all normal",
    }
    return readings.get(machine_id, f"No data found for {machine_id}")


tools = [get_machine_status]

# 2. A local LLM that knows about the tools
llm = ChatOllama(model="llama3.1", temperature=0).bind_tools(tools)


# 3. The state: a list of messages that grows as the agent works
class State(TypedDict):
    messages: Annotated[list, add_messages]


# 4. The agent node: ask the LLM what to do next
def agent(state: State):
    return {"messages": [llm.invoke(state["messages"])]}


# 5. Build the graph: agent -> tools -> agent ... -> end
graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # tool call? go to tools, else END
graph.add_edge("tools", "agent")
app = graph.compile()


if __name__ == "__main__":
    system = SystemMessage(
        "You are a maintenance assistant. Always check machine data with your tools before answering."
    )
    question = HumanMessage("Is pump-01 OK? What should the technician check first?")
    result = app.invoke({"messages": [system, question]})
    for m in result["messages"]:
        m.pretty_print()
