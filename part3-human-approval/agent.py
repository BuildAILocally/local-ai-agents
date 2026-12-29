"""Part 3: human approval before your local AI agent acts (LangGraph + Ollama).

New in Part 3:
  * create_work_order now PAUSES the graph with interrupt() and asks a human
  * the human answers yes/no; the graph resumes with Command(resume=...)
  * read-only tools (status, manual) still run without asking
  Everything from Parts 1 and 2 stays: tools, memory (checkpointer), chat loop.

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
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

# --- Fake data for the demo (in a real system: your database, PDFs, ticket system) ---
READINGS = {
    "pump-01": "temperature 92 C (limit 80 C), vibration 7.1 mm/s (limit 4.5 mm/s)",
    "pump-02": "temperature 61 C, vibration 2.3 mm/s, all normal",
}
MANUAL = {
    "overheating": "Overheating: 1) check the cooling fan and air vents for blockage, "
                   "2) check the lubricant level, 3) let the pump cool down before inspection.",
    "vibration": "High vibration: 1) listen for bearing noise and check bearing wear, "
                 "2) check shaft alignment, 3) tighten the mounting bolts.",
    "noise": "Unusual noise: 1) check for loose parts, 2) inspect the impeller for damage.",
}
WORK_ORDERS = []


# --- 1. Tools ---
@tool
def get_machine_status(machine_id: str) -> str:
    """Return the latest sensor readings for a machine, e.g. 'pump-01'."""
    return READINGS.get(machine_id, f"No data found for {machine_id}")


@tool
def search_manual(problem: str) -> str:
    """Look up repair steps in the maintenance manual, e.g. 'overheating' or 'vibration'."""
    hits = [text for key, text in MANUAL.items() if key in problem.lower()]
    return "\n".join(hits) or "No manual section found. Try 'overheating', 'vibration' or 'noise'."


@tool
def create_work_order(machine_id: str, issue: str, priority: str = "medium") -> str:
    """Create a maintenance work order. priority must be 'low', 'medium' or 'high'."""
    # Pause the graph and ask a human. The checkpointer saves everything while we wait.
    answer = interrupt({"action": "create_work_order", "machine_id": machine_id,
                        "issue": issue, "priority": priority})
    if str(answer).strip().lower() not in {"y", "yes"}:
        return f"Cancelled: the user did NOT approve a work order for {machine_id}."
    order_id = f"WO-{1001 + len(WORK_ORDERS)}"
    WORK_ORDERS.append({"id": order_id, "machine": machine_id, "issue": issue, "priority": priority})
    return f"Created {order_id} for {machine_id}: {issue} (priority: {priority})"


tools = [get_machine_status, search_manual, create_work_order]

# --- 2. The local LLM, now with three tools ---
llm = ChatOllama(model="llama3.1", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(
    "You are a maintenance assistant. Always check machine data with your tools before answering. "
    "Use the manual for repair steps. Only create a work order when the user asks for one. "
    "If a work order is cancelled, tell the user and do not try again."
)


# --- 3. State and agent node (same as Part 1, plus the system message) ---
class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state: State):
    return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}


# --- 4. Same graph as Part 1 ... ---
graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

# --- 5. ... but compiled with a checkpointer = memory ---
app = graph.compile(checkpointer=MemorySaver())


def chat(thread_id: str = "technician-1"):
    config = {"configurable": {"thread_id": thread_id}}
    print("Maintenance assistant. Type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"", "quit", "exit"}:
            break
        result = app.invoke({"messages": [HumanMessage(question)]}, config)

        # --- New in Part 3: the graph may pause and ask for approval ---
        while "__interrupt__" in result:
            req = result["__interrupt__"][0].value
            print(f"\n⚠️  Approval needed: create a {req['priority']}-priority work order "
                  f"for {req['machine_id']} ({req['issue']})")
            answer = input("Approve? (yes/no): ")
            result = app.invoke(Command(resume=answer), config)

        print("Agent:", result["messages"][-1].content)


if __name__ == "__main__":
    chat()
