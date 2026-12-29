# Local AI Agents

Code for the **Build AI Locally** YouTube series: AI agents that run 100% on your own computer, with no API keys and no costs.

| Part | Topic | Video | Code |
|------|-------|-------|------|
| 1 | Your first local AI agent: LangGraph + Ollama | [Watch](https://youtu.be/HZ2gZP0m-LI) | [`part1-first-agent/`](part1-first-agent/) |
| 2 | Memory + more tools: manual search and work orders | [Watch](https://youtu.be/ACw2x6x3W2I) | [`part2-memory-and-tools/`](part2-memory-and-tools/) |
| 3 | Human approval before the agent acts (final part) | see the channel | [`part3-human-approval/`](part3-human-approval/) |

## Part 1: what you build

A small maintenance assistant. You ask *"Is pump-01 OK?"* and the agent:

1. decides it needs data and calls the `get_machine_status` tool,
2. reads the sensor readings (temperature and vibration above their limits),
3. answers using the real numbers instead of guessing.

```
START → agent ──tool call?──→ tools
          ↑                     │
          └──────── result ─────┘
          │
          └── no tool call ──→ END
```

## Part 2: what's new

The same agent, now with:

- **Memory**: `graph.compile(checkpointer=MemorySaver())` plus a `thread_id` per conversation, so follow-up questions like *"What does the manual say about it?"* work.
- **`search_manual`**: looks up repair steps in a small maintenance manual.
- **`create_work_order`**: creates a work order (only when the user asks, enforced by the system message).
- **A chat loop** in the terminal:

```bash
python part2-memory-and-tools/agent.py
```

Example conversation:

```
You: Is pump-01 OK?
Agent: No. pump-01 is overheating (92 °C) and vibration is too high.
You: What does the manual say about it?
Agent: Check the cooling fan and vents, lubricant level, bearings, alignment and bolts.
You: Create a high-priority work order for it.
Agent: Done. Created WO-1001 for pump-01 (priority: high).
```

## Part 3: what's new (final part)

The agent now **asks you before it acts**:

- `create_work_order` calls `interrupt(...)`, which **pauses the graph** and saves its state with the checkpointer.
- The chat loop shows the request and asks *Approve? (yes/no)*.
- `app.invoke(Command(resume=answer), config)` continues exactly where it paused.
- Read-only tools (`get_machine_status`, `search_manual`) still run without asking.

```bash
python part3-human-approval/agent.py
```

```
You: Create a high-priority work order for pump-01.
⚠️  Approval needed: create a high-priority work order for pump-01 (overheating and high vibration)
Approve? (yes/no): yes
Agent: Done. Created WO-1001 for pump-01 (priority: high).
```

With Parts 1–3 you have a complete local agent: **tools**, **memory** and **human approval**, all running on your own computer.

## Setup

1. Install Ollama: <https://ollama.com>
2. Download the model (once, about 5 GB):
   ```bash
   ollama pull llama3.1
   ```
3. Install the Python packages (Python 3.10 or newer):
   ```bash
   pip install -r requirements.txt
   ```

## Run

```bash
python part1-first-agent/agent.py
```

You will see the full message flow: the question, the tool call, the tool result and the final answer. The model's exact wording will differ from run to run.

## Test without Ollama

The tests replace the model with a scripted fake, so they run in a second, without downloading anything:

```bash
pip install pytest
pytest -q
```

## Files

```
part1-first-agent/agent.py        # Part 1: the first agent
part2-memory-and-tools/agent.py   # Part 2: memory + manual + work orders
tests/test_part1.py               # checks the agent → tools → agent loop
part3-human-approval/agent.py     # Part 3: human approval with interrupt()
tests/test_part2.py               # checks memory across turns and the new tools
tests/test_part3.py               # checks pause → approve / reject → resume
requirements.txt
```

## Troubleshooting

- **`model "llama3.1" not found`**: run `ollama pull llama3.1` first.
- **Connection refused**: make sure Ollama is running (open the Ollama app, or run `ollama serve`).
- **The model answers without calling the tool**: smaller models sometimes skip tools. Keep `temperature=0` and the system message as in the code, or try `qwen2.5` (`ollama pull qwen2.5` and change `model=` in `agent.py`).

## License

MIT
