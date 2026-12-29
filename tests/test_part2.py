"""Checks Part 2 (memory + tools) without Ollama, using a scripted fake model.

Run:  pip install pytest  &&  pytest -q
"""
import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

_path = Path(__file__).resolve().parents[1] / "part2-memory-and-tools" / "agent.py"
_spec = importlib.util.spec_from_file_location("agent_part2", _path)
agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent)


def call(name, args, i):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def test_tools():
    assert "Overheating" in agent.search_manual.invoke({"problem": "pump is overheating"})
    assert "No manual section" in agent.search_manual.invoke({"problem": "leak"})
    out = agent.create_work_order.invoke({"machine_id": "pump-01", "issue": "x", "priority": "high"})
    assert out.startswith("Created WO-")


def test_memory_across_turns(monkeypatch):
    seen = []  # number of messages the model receives on each call

    replies = iter([
        call("get_machine_status", {"machine_id": "pump-01"}, 1),
        AIMessage("pump-01 is NOT OK: overheating and high vibration."),
        call("search_manual", {"problem": "overheating and vibration"}, 2),
        AIMessage("The manual says: check the cooling fan, lubricant and bearings."),
        call("create_work_order", {"machine_id": "pump-01", "issue": "overheating", "priority": "high"}, 3),
        AIMessage("Done: work order created."),
    ])

    def fake(msgs):
        seen.append(len(msgs))
        return next(replies)

    monkeypatch.setattr(agent, "llm", RunnableLambda(fake))
    agent.WORK_ORDERS.clear()
    cfg = {"configurable": {"thread_id": "test-thread"}}

    agent.app.invoke({"messages": [HumanMessage("Is pump-01 OK?")]}, cfg)
    agent.app.invoke({"messages": [HumanMessage("What does the manual say about it?")]}, cfg)
    r = agent.app.invoke({"messages": [HumanMessage("Create a high-priority work order for it.")]}, cfg)

    # memory: the 3rd question is answered with the whole conversation in the state
    assert sum(isinstance(m, HumanMessage) for m in r["messages"]) == 3
    assert seen[2] > seen[0]                       # 2nd turn sees the 1st turn's messages
    assert agent.WORK_ORDERS[0]["priority"] == "high"
    assert any(isinstance(m, ToolMessage) and "WO-1001" in m.content for m in r["messages"])

    # a new thread_id starts with an empty memory
    monkeypatch.setattr(agent, "llm", RunnableLambda(lambda m: AIMessage("hi")))
    r2 = agent.app.invoke({"messages": [HumanMessage("hello")]}, {"configurable": {"thread_id": "other"}})
    assert len(r2["messages"]) == 2
