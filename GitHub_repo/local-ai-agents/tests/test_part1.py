"""Checks the Part 1 agent loop without Ollama, using a scripted fake model.

Run:  pip install pytest  &&  pytest -q
"""
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part1-first-agent"))
import agent  # noqa: E402


def test_tool_reads_sensor_data():
    out = agent.get_machine_status.invoke({"machine_id": "pump-01"})
    assert "92 C" in out
    assert "No data" in agent.get_machine_status.invoke({"machine_id": "pump-99"})


def test_agent_calls_tool_then_answers(monkeypatch):
    replies = iter([
        AIMessage("", tool_calls=[{"name": "get_machine_status",
                                    "args": {"machine_id": "pump-01"}, "id": "call_1"}]),
        AIMessage("pump-01 is NOT OK: check bearings and cooling first."),
    ])
    monkeypatch.setattr(agent, "llm", RunnableLambda(lambda _msgs: next(replies)))

    result = agent.app.invoke({"messages": [HumanMessage("Is pump-01 OK?")]})
    msgs = result["messages"]

    assert msgs[1].tool_calls[0]["name"] == "get_machine_status"   # 1. model asks for the tool
    assert isinstance(msgs[2], ToolMessage) and "92 C" in msgs[2].content  # 2. tool result
    assert "NOT OK" in msgs[-1].content                              # 3. final answer
