"""Checks Part 3 (human approval) without Ollama, using a scripted fake model.

Run:  pip install pytest  &&  pytest -q
"""
import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

_path = Path(__file__).resolve().parents[1] / "part3-human-approval" / "agent.py"
_spec = importlib.util.spec_from_file_location("agent_part3", _path)
agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent)


def wo_call(i):
    return AIMessage("", tool_calls=[{"name": "create_work_order", "id": f"call_{i}",
                                      "args": {"machine_id": "pump-01", "issue": "overheating", "priority": "high"}}])


def run_with_answer(monkeypatch, answer, thread):
    replies = iter([wo_call(1), AIMessage("final answer")])
    monkeypatch.setattr(agent, "llm", RunnableLambda(lambda _m: next(replies)))
    agent.WORK_ORDERS.clear()
    cfg = {"configurable": {"thread_id": thread}}

    r = agent.app.invoke({"messages": [HumanMessage("Create a work order for pump-01")]}, cfg)
    # the graph paused BEFORE creating anything
    assert "__interrupt__" in r
    req = r["__interrupt__"][0].value
    assert req["machine_id"] == "pump-01" and req["priority"] == "high"
    assert agent.WORK_ORDERS == []

    r = agent.app.invoke(Command(resume=answer), cfg)
    assert "__interrupt__" not in r
    tool_msgs = [m for m in r["messages"] if isinstance(m, ToolMessage)]
    return tool_msgs[-1].content


def test_approved(monkeypatch):
    out = run_with_answer(monkeypatch, "yes", "t-yes")
    assert out.startswith("Created WO-1001")
    assert len(agent.WORK_ORDERS) == 1


def test_rejected(monkeypatch):
    out = run_with_answer(monkeypatch, "no", "t-no")
    assert out.startswith("Cancelled")
    assert agent.WORK_ORDERS == []


def test_read_only_tools_do_not_ask(monkeypatch):
    replies = iter([AIMessage("", tool_calls=[{"name": "get_machine_status", "id": "c1",
                                                "args": {"machine_id": "pump-01"}}]),
                    AIMessage("pump-01 is overheating")])
    monkeypatch.setattr(agent, "llm", RunnableLambda(lambda _m: next(replies)))
    r = agent.app.invoke({"messages": [HumanMessage("Is pump-01 OK?")]}, {"configurable": {"thread_id": "t-ro"}})
    assert "__interrupt__" not in r
