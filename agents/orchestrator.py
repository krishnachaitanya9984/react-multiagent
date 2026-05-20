import sys, os
sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langsmith import Client, traceable
from typing import TypedDict, Annotated, List
import operator
import json
import uuid

from agents.worker_agents import (
    search_agent, file_agent, api_agent, run_worker
)

ls_client = Client()

ORCHESTRATOR_MODEL = os.getenv("ORCHESTRATOR_MODEL", "claude-sonnet-4-20250514")
SENSITIVE_ACTIONS  = {"write_file", "append_to_file", "call_rest_api"}

# ─────────────────────────────────────────
# Orchestrator State
# ─────────────────────────────────────────
class OrchestratorState(TypedDict):
    messages:         Annotated[list, operator.add]
    user_input:       str
    plan:             List[dict]   # list of steps from orchestrator
    current_step:     int          # which step we're on
    step_results:     List[str]    # results from each step
    final_answer:     str
    hitl_decision:    str          # "approved" | "rejected" | ""
    rejection_reason: str

# ─────────────────────────────────────────
# Orchestrator LLM
# ─────────────────────────────────────────
def create_llm_with_retry(model: str):
    """Creates an LLM that auto-retries on 529 overload errors."""
    llm = ChatAnthropic(
        model=model,
        max_retries=3,          # retry up to 3 times
        timeout=60,             # wait up to 60s per request
    )
    return llm

orchestrator_llm = create_llm_with_retry(ORCHESTRATOR_MODEL)

# With this — use Haiku for planning simple tasks, Sonnet for complex ones
orchestrator_llm_fast   = ChatAnthropic(
    model=os.getenv("WORKER_MODEL"),        # Haiku — fast planning
    max_retries=3,
    timeout=60,
)
orchestrator_llm_strong = ChatAnthropic(
    model=os.getenv("ORCHESTRATOR_MODEL"),  # Sonnet — complex synthesis
    max_retries=3,
    timeout=60,
)


ORCHESTRATOR_SYSTEM = """You are an orchestrator managing these agents:
1. search_agent  — web search
2. file_agent    — read/write files  [requires_approval: true for writes]
3. api_agent     — REST API calls    [requires_approval: true]

STRICT RULES:
- Use MINIMUM steps needed — if search alone answers it, use 1 step
- Only add file_agent if user explicitly asks to save something
- Only add api_agent if user gives a specific URL to call
- Maximum 3 steps total

Respond ONLY with JSON:
{
  "plan": [
    {"step": 1, "agent": "search_agent", "task": "...", "requires_approval": false}
  ]
}"""


# ─────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────

@traceable(name="Orchestrator - Plan")
def plan_node(state: OrchestratorState):
    """Orchestrator creates a step-by-step plan."""
    print(f"\n[ORCHESTRATOR] Planning task...")

    response = orchestrator_llm_fast.invoke([
        SystemMessage(content=ORCHESTRATOR_SYSTEM),
        HumanMessage(content=f"Create a plan for this request: {state['user_input']}")
    ])

    # Parse the JSON plan
    try:
        raw  = response.content
        # Strip markdown code fences if present
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        plan_data = json.loads(raw.strip())
        plan      = plan_data["plan"]
    except Exception as e:
        print(f"  [WARNING] Plan parsing failed: {e}. Using fallback.")
        plan = [{
            "step": 1,
            "agent": "search_agent",
            "task": state["user_input"],
            "requires_approval": False
        }]

    print(f"  [PLAN] {len(plan)} steps:")
    for s in plan:
        approval = "[needs approval]" if s.get("requires_approval") else ""
        print(f"    Step {s['step']}: [{s['agent']}] {s['task'][:60]} {approval}")

    # Log plan to LangSmith
    ls_client.create_run(
        id=uuid.uuid4(),
        name="Orchestrator Plan",
        run_type="chain",
        inputs={"user_input": state["user_input"]},
        outputs={"plan": plan},
        project_name=os.getenv("LANGCHAIN_PROJECT"),
    )

    return {
        "plan":         plan,
        "current_step": 0,
        "step_results": [],
        "messages":     [response],
    }


@traceable(name="Orchestrator - Execute Step")
def execute_step_node(state: OrchestratorState):
    """Execute the current step by delegating to the right worker."""
    plan         = state["plan"]
    current_step = state["current_step"]

    print(f"[execute] running step {current_step} of {len(plan)}")

    if current_step >= len(plan):
        return {}

    step      = plan[current_step]
    agent_map = {
        "search_agent": (search_agent, "Search Agent"),
        "file_agent":   (file_agent,   "File Agent"),
        "api_agent":    (api_agent,    "API Agent"),
    }

    agent_key       = step["agent"]
    agent, name     = agent_map.get(agent_key, (search_agent, "Search Agent"))

    result = run_worker(agent, name, step["task"])

    updated_results = state.get("step_results", []) + [
        f"Step {step['step']} ({name}): {result}"
    ]

    return {
        "step_results": updated_results,
        "current_step": current_step + 1,   # ← increment AFTER execution
        "hitl_decision": "",                # ← clear decision after use
    }

@traceable(name="HITL Approval - Orchestrator")
def hitl_node(state: OrchestratorState):
    """Pause and ask human approval before sensitive steps."""
    plan         = state["plan"]
    current_step = state["current_step"]
    step         = plan[current_step]

    decision = interrupt({
        "question":  f"Orchestrator wants to run Step {step['step']}",
        "agent":     step["agent"],
        "task":      step["task"],
        "prompt":    "Type 'approve' or 'reject <reason>'",
    })

    decision_str = str(decision).strip().lower()

    if decision_str.startswith("reject"):
        parts  = decision_str.split(" ", 1)
        reason = parts[1] if len(parts) > 1 else "No reason given"

        try:
            ls_client.create_run(
                id=uuid.uuid4(),
                name="HITL Decision",
                run_type="tool",
                inputs={"step": step},
                outputs={"decision": "rejected", "reason": reason},
                project_name=os.getenv("LANGCHAIN_PROJECT"),
            )
        except Exception:
            pass

        return {
            "hitl_decision":    "rejected",
            "rejection_reason": reason,
            "step_results": state.get("step_results", []) + [
                f"Step {step['step']} ({step['agent']}): REJECTED — {reason}"
            ],
            "current_step": current_step + 1,  # skip step
        }

    # ── Approved ──────────────────────────────────────
    try:
        ls_client.create_run(
            id=uuid.uuid4(),
            name="HITL Decision",
            run_type="tool",
            inputs={"step": step},
            outputs={"decision": "approved"},
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )
    except Exception:
        pass

    # ── Key fix: explicitly set decision in state ─────
    return {
        "hitl_decision": "approved",
        "pending_tool":  step["agent"],
        "pending_args":  step,
    }


def after_hitl(state: OrchestratorState):
    """Route after HITL decision."""
    decision     = state.get("hitl_decision", "")
    current_step = state.get("current_step", 0)
    plan         = state.get("plan", [])

    print(f"[after_hitl] decision={decision} current_step={current_step}")

    if decision == "approved":
        return "execute"

    # Rejected — current_step already incremented in hitl_node
    if current_step >= len(plan):
        return "synthesize"

    return "route"

@traceable(name="Orchestrator - Synthesize")
def synthesize_node(state: OrchestratorState):

    step_results = state["step_results"]
    results_text = "\n".join(step_results)

    if len(step_results) == 1 and "REJECTED" not in step_results[0]:
        print(f"\n[ORCHESTRATOR] Single step — synthesizing with Haiku...")
        model   = orchestrator_llm_fast
        sys_msg = """You are a helpful assistant presenting agent results to a user.
RULES:
- Present ALL specific data points, numbers, and facts from the agent result
- Never omit numeric values like counts, statistics, or measurements
- Keep the same facts but present them in clean readable prose
- Do not add information not in the agent result
- Do not say things like 'based on the agent result' or mention internal tools"""

        user_msg = f"""User asked: {state['user_input']}

Agent found this data:
{results_text}

Present this data clearly to the user. Include ALL numbers and facts."""

    else:
        print(f"\n[ORCHESTRATOR] Multi step — synthesizing with Sonnet...")
        model   = orchestrator_llm_strong

        # ── Key change: tell Sonnet to narrate what was done ──
        sys_msg = """You are a helpful assistant summarizing what your agent team did and found.
RULES:
- Briefly state what actions were taken (searched, saved, called API)
- Present ALL facts, data, and findings from the results
- Confirm any file saves or API calls that were completed
- Never mention internal agent names (say 'I searched' not 'search_agent did')
- Never mention tool names
- Be factual — only report what the agents actually found and did"""

        user_msg = f"""User asked: {state['user_input']}

What the agents did and found:
{results_text}

Write a response that:
1. Confirms what actions were completed (search, file save, API call)
2. Presents all the findings clearly
3. Sounds like a single helpful assistant speaking to the user"""

    response = model.invoke([
        SystemMessage(content=sys_msg),
        HumanMessage(content=user_msg),
    ])

    final_answer = response.content
    print(f"\n[FINAL ANSWER]\n{final_answer}")
    return {"final_answer": final_answer, "messages": [response]}


# ─────────────────────────────────────────
# Routing
# ─────────────────────────────────────────
def route_next_step(state: OrchestratorState):
    plan         = state["plan"]
    current_step = state["current_step"]

    print(f"[route] current_step={current_step} plan_len={len(plan)}")

    if current_step >= len(plan):
        print(f"[route] → synthesize")
        return "synthesize"

    step = plan[current_step]
    print(f"[route] → next step: {step['agent']} requires_approval={step.get('requires_approval')}")

    if step.get("requires_approval"):
        return "hitl"
    return "execute"





# ─────────────────────────────────────────
# Build Orchestrator Graph
# ─────────────────────────────────────────
checkpointer = MemorySaver()

graph = StateGraph(OrchestratorState)

graph.add_node("plan",       plan_node)
graph.add_node("route",      lambda s: s)   # passthrough router node
graph.add_node("hitl",       hitl_node)
graph.add_node("execute",    execute_step_node)
graph.add_node("synthesize", synthesize_node)

graph.set_entry_point("plan")
graph.add_edge("plan", "route")

graph.add_conditional_edges(
    "route",
    route_next_step,
    {"hitl": "hitl", "execute": "execute", "synthesize": "synthesize"}
)

graph.add_conditional_edges(
    "hitl",
    after_hitl,
    {"execute": "execute", "route": "route", "synthesize": "synthesize"}
)

graph.add_edge("execute",    "route")
graph.add_edge("synthesize", END)

react_agent = graph.compile(checkpointer=checkpointer)