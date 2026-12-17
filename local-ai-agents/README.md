# Local AI Agents

Code for the **Build AI Locally** YouTube series: AI agents that run 100% on your own computer, with no API keys and no costs.

| Part | Topic | Video | Code |
|------|-------|-------|------|
| 1 | Your first local AI agent: LangGraph + Ollama | [Watch](https://youtu.be/HZ2gZP0m-LI) | [`part1-first-agent/`](part1-first-agent/) |
| 2 | Memory and more tools | coming soon | |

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
part1-first-agent/agent.py   # the agent from Part 1
tests/test_part1.py          # checks the agent → tools → agent loop
requirements.txt
```

## Troubleshooting

- **`model "llama3.1" not found`**: run `ollama pull llama3.1` first.
- **Connection refused**: make sure Ollama is running (open the Ollama app, or run `ollama serve`).
- **The model answers without calling the tool**: smaller models sometimes skip tools. Keep `temperature=0` and the system message as in the code, or try `qwen2.5` (`ollama pull qwen2.5` and change `model=` in `agent.py`).

## License

MIT
