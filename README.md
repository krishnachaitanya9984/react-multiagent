# ReAct Multi-Agent System with Human-in-the-Loop & LangSmith Evaluation

A production-grade multi-agent AI system built with LangGraph, featuring Human-in-the-Loop (HITL) checkpointing, LangSmith observability, and a Streamlit UI. The system uses an orchestrator pattern where a powerful planning model delegates tasks to specialized worker agents.

---

## Architecture

```
User Input
    ↓
[ORCHESTRATOR]  ← Claude Sonnet — plans, delegates, synthesizes
    ↓
  ┌─────────────────────────────────────┐
  ↓             ↓                       ↓
[SEARCH       [FILE                 [API
 AGENT]        AGENT]               AGENT]
  ↓             ↓                       ↓
web_search   write/read            call_rest_api
             list/append
  └─────────────────────────────────────┘
    ↓
[HITL CHECKPOINT] ← Human approves/rejects sensitive actions
    ↓
[SYNTHESIZE] ← Orchestrator combines results into final answer
    ↓
User Output + LangSmith Trace
```

---

## Features

- **Multi-Agent Orchestration** — Orchestrator plans tasks and delegates to specialized workers
- **ReAct Loop** — Each agent follows Reason → Act → Observe cycles using LangGraph
- **Human-in-the-Loop** — Agent pauses for human approval before sensitive actions (file writes, API calls)
- **Three Specialized Agents** — Search, File I/O, and REST API agents with dedicated tools
- **LangSmith Observability** — Automatic tracing + custom logging for every run
- **Automated Evaluation** — Three-tier eval suite (exact match, LLM-as-judge, process scoring)
- **Streamlit UI** — Real-time chat interface with HITL approval buttons and eval dashboard
- **Cost Optimized** — Haiku for workers, Sonnet for orchestration; Haiku for single-step synthesis

---

## Project Structure

```
react-multiagent/
├── .env                        # API keys and config (never committed)
├── .env.example                # Template for required environment variables
├── main.py                     # CLI entry point for testing
├── test_setup.py               # Verify all API connections
│
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py         # Master orchestrator + LangGraph graph definition
│   └── worker_agents.py        # Search, File, and API worker agents
│
├── tools/
│   ├── __init__.py
│   ├── search_tool.py          # Tavily web search tool
│   ├── file_tool.py            # File read/write/list/append tools
│   └── api_tool.py             # REST API call tool with smart JSON extraction
│
├── ui/
│   ├── app.py                  # Streamlit UI — layout and rendering only
│   ├── agent_runner.py         # Agent execution and streaming logic
│   └── session.py              # Session state management
│
├── evals/
│   ├── eval_dataset.py         # 5 evaluation scenarios with ground truth
│   ├── evaluators.py           # Exact match, LLM-as-judge, process evaluators
│   └── langsmith_eval.py       # Eval runner with timing and reporting
│
└── agent_files/                # Runtime files written by the agent (gitignored)
    └── eval_report.json        # Latest eval results
```

---

## Setup

### 1. Clone and create virtual environment

```bash
git clone https://github.com/yourusername/react-multiagent.git
cd react-multiagent
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install langgraph langchain-anthropic langchain-community \
            tavily-python langsmith streamlit python-dotenv \
            langchain-core httpx streamlit-extras openai
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...          # console.anthropic.com
LANGCHAIN_API_KEY=ls__...             # smith.langchain.com
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=react-multiagent
TAVILY_API_KEY=tvly-...               # app.tavily.com
ORCHESTRATOR_MODEL=claude-sonnet-4-20250514
WORKER_MODEL=claude-haiku-4-5-20251001
PYTHONIOENCODING=utf-8
```

### 4. Verify setup

```bash
python test_setup.py
```

Expected output:
```
✅ Anthropic: Hello!
✅ Tavily: [search result title]
✅ LangSmith connected, project: react-multiagent
```

---

## How It Works

### Step 1 — User sends a message

The user types a request in the Streamlit UI or CLI. Example:

```
"Search for LangGraph features and save a summary to report.txt"
```

### Step 2 — Orchestrator creates a plan

The orchestrator (Claude Sonnet) analyzes the request and produces a structured JSON plan:

```json
{
  "plan": [
    {"step": 1, "agent": "search_agent", "task": "Search for LangGraph features", "requires_approval": false},
    {"step": 2, "agent": "file_agent",   "task": "Save summary to report.txt",    "requires_approval": true}
  ]
}
```

### Step 3 — Steps execute sequentially

Each step is routed to the appropriate worker agent:

- **search_agent** → calls `web_search` via Tavily API → returns summarized findings
- **file_agent** → calls `write_file`, `read_file`, `list_files`, or `append_to_file`
- **api_agent** → calls `call_rest_api` → extracts and formats key fields from response

### Step 4 — HITL checkpoint on sensitive actions

When a step has `requires_approval: true`, the graph **pauses** and waits for human input:

```
⏸️ APPROVAL NEEDED
   Agent: file_agent
   Task:  Save summary to report.txt
   [✅ Approve]  [❌ Reject]
```

- **Approve** → step executes, agent continues
- **Reject** → step is skipped, agent acknowledges and adjusts final answer

### Step 5 — Orchestrator synthesizes results

After all steps complete, the orchestrator combines all worker results into a coherent final answer and presents it to the user.

### Step 6 — LangSmith traces the full run

Every run is automatically traced in LangSmith with:
- Full message history per node
- Tool inputs and outputs
- Latency per step
- Token usage and cost
- Custom feedback scores (composite, exact match, judge, process)

---

## Running the System

### Streamlit UI (recommended)

```bash
streamlit run ui/app.py
```

Opens at `http://localhost:8501` with:
- Chat interface with real-time agent activity
- HITL approval/reject buttons
- Step-by-step plan tracker
- Activity log
- Eval dashboard

### CLI

```bash
python main.py
```

### Run evaluation suite

```bash
python -m evals.langsmith_eval
```

---

## Evaluation

The system includes a three-tier automated evaluation suite across 5 scenarios:

| Scenario | Tests |
|---|---|
| `happy_path_search` | Simple web search, correct agent selection |
| `multi_step_search_and_save` | Search + file write chaining |
| `api_call` | REST API call + data extraction |
| `edge_case_vague` | Graceful handling of ambiguous input |
| `full_pipeline` | All 3 agents in sequence |

### Scoring

Each run is scored on three dimensions:

| Evaluator | Weight | What it checks |
|---|---|---|
| **Exact Match** | 35% | Keywords present, correct agents used, min length, plan steps |
| **LLM-as-Judge** | 45% | Relevance, accuracy, completeness, clarity (Claude Haiku) |
| **Process Score** | 20% | Step completion rate, HITL handling, error rate |

### Baseline results

```
ID           Scenario                     Composite   Exact   Judge  Process
─────────────────────────────────────────────────────────────────────────────
eval_001     happy_path_search               0.99      1.00    0.97    1.00
eval_002     multi_step_search_and_save      0.98      1.00    0.95    1.00
eval_003     api_call                        1.00      1.00    1.00    1.00
eval_004     edge_case_vague                 0.99      1.00    0.99    1.00
eval_005     full_pipeline                   0.86      1.00    0.70    1.00
─────────────────────────────────────────────────────────────────────────────
AVERAGE                                      0.97
Pass Rate                                    5/5
Avg Latency                                  18.4s
```

---

## Key Design Decisions

### Model split — Sonnet for planning, Haiku for execution

```python
ORCHESTRATOR_MODEL = claude-sonnet-4-20250514   # complex planning + synthesis
WORKER_MODEL       = claude-haiku-4-5-20251001  # fast tool execution
```

Haiku is ~5-15x cheaper and 4-5x faster for straightforward tool-calling tasks.

### HITL — sensitive tools require approval

The following tools always require human approval before execution:

- `write_file` — prevents unwanted file creation
- `append_to_file` — prevents unwanted data appending
- `call_rest_api` — prevents unwanted external API calls

### Thread ID vs Run ID

- `thread_id` → LangGraph conversation memory (HITL resume)
- `run_id` → LangSmith observability (tracing + scoring)

These are completely separate concerns on purpose.

### Tool output quality

The `call_rest_api` tool extracts structured fields from API responses rather than returning raw JSON. For GitHub repos it explicitly surfaces `stargazers_count`, `forks_count`, `language` etc. so the LLM never has to parse JSON blobs.

### UI separation of concerns

```
ui/session.py      → owns all session state (single source of truth)
ui/agent_runner.py → owns agent execution logic (no UI code)
ui/app.py          → owns rendering only (no business logic)
```

---

## LangSmith Integration

### Automatic tracing

Set these environment variables and all LangGraph runs are traced automatically:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=react-multiagent
```

### Custom logging

The system adds custom spans on top of automatic tracing:

```python
# Custom run with explicit ID
run_id = uuid.uuid4()
ls_client.create_run(id=run_id, name="...", run_type="chain", inputs={...})

# Custom feedback scores
ls_client.create_feedback(run_id=run_id, key="composite_score", score=0.97)

# Traceable decorator for any function
@traceable(name="Agent Reasoning Node")
def agent_node(state): ...
```

---

## Windows-specific Notes

- All file operations use `encoding='utf-8'` explicitly
- `sys.stdout.reconfigure(encoding='utf-8')` at top of every file
- `PYTHONIOENCODING=utf-8` in `.env`
- Use `python -m evals.langsmith_eval` (not `python evals/langsmith_eval.py`) for correct imports
- `MemorySaver` used instead of `SqliteSaver` (cross-platform compatibility)

---

## API Keys Required

| Service | Environment Variable | Get it at |
|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` | console.anthropic.com |
| LangSmith | `LANGCHAIN_API_KEY` | smith.langchain.com |
| Tavily | `TAVILY_API_KEY` | app.tavily.com |

---

## Built With

- [LangGraph](https://github.com/langchain-ai/langgraph) — Agent graph framework
- [LangChain](https://github.com/langchain-ai/langchain) — LLM tooling
- [Anthropic Claude](https://anthropic.com) — LLM provider (Sonnet + Haiku)
- [LangSmith](https://smith.langchain.com) — Observability and evaluation
- [Tavily](https://tavily.com) — Web search API
- [Streamlit](https://streamlit.io) — UI framework
