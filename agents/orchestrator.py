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
orchestrator_llm = ChatAnthropic(model=ORCHESTRATOR_MODEL)

ORCHESTRATOR_SYSTEM = """You are a master orchestrator agent managing a team of specialized agents:

1. SEARCH AGENT  — searches the web for current information
2. FILE AGENT    — reads and writes files
3. API AGENT     — makes REST API calls

Your job:
1. PLAN  — break the user request into clear sequential steps
2. DELEGATE — assign each step to the right agent
3. SYNTHESIZE — combine all results into a final answer

When planning, respond ONLY with valid JSON in this exact format:
{
  "plan": [
    {
      "step": 1,
      "agent": "search_agent",
      "task": "search for X",
      "requires_approval": false
    },
    {
      "step": 2,
      "agent": "file_agent",
      "task": "save the results to file X",
      "requires_approval": true
    }
  ]
}

Agent names must be exactly: search_agent, file_agent, api_agent
Set requires_approval=true for: file writes, api calls, append operations."""


# ─────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────

@traceable(name="Orchestrator - Plan")
def plan_node(state: OrchestratorState):
    """Orchestrator creates a step-by-step plan."""
    print(f"\n[ORCHESTRATOR] Planning task...")

    response = orchestrator_llm.invoke([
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

    if current_step >= len(plan):
        return {}

    step      = plan[current_step]
    agent_map = {
        "search_agent": (search_agent, "Search Agent"),
        "file_agent":   (file_agent,   "File Agent"),
        "api_agent":    (api_agent,    "API Agent"),
    }

    agent_key  = step["agent"]
    agent, name = agent_map.get(agent_key, (search_agent, "Search Agent"))

    result = run_worker(agent, name, step["task"])

    return {
        "step_results": state["step_results"] + [f"Step {step['step']} ({name}): {result}"],
        "current_step": current_step + 1,
        "hitl_decision": "",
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

        ls_client.create_run(
            id=uuid.uuid4(),
            name="HITL Decision",
            run_type="tool",
            inputs={"step": step},
            outputs={"decision": "rejected", "reason": reason},
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )
        return {
            "hitl_decision":    "rejected",
            "rejection_reason": reason,
            "step_results": state["step_results"] + [
                f"Step {step['step']} ({step['agent']}): REJECTED — {reason}"
            ],
            "current_step": current_step + 1,  # skip this step
        }

    ls_client.create_run(
        id=uuid.uuid4(),
        name="HITL Decision",
        run_type="tool",
        inputs={"step": step},
        outputs={"decision": "approved"},
        project_name=os.getenv("LANGCHAIN_PROJECT"),
    )
    return {"hitl_decision": "approved"}


@traceable(name="Orchestrator - Synthesize")
def synthesize_node(state: OrchestratorState):
    """Orchestrator combines all step results into a final answer."""
    print(f"\n[ORCHESTRATOR] Synthesizing results...")

    results_text = "\n".join(state["step_results"])

    response = orchestrator_llm.invoke([
        SystemMessage(content="You are a helpful assistant. Synthesize the results from your agents into a clear, well-structured final answer for the user."),
        HumanMessage(content=f"""
Original request: {state['user_input']}

Results from agents:
{results_text}

Please provide a clear, comprehensive final answer.
""")
    ])

    final_answer = response.content
    print(f"\n[FINAL ANSWER]\n{final_answer}")

    return {
        "final_answer": final_answer,
        "messages":     [response],
    }


# ─────────────────────────────────────────
# Routing
# ─────────────────────────────────────────
def route_next_step(state: OrchestratorState):
    plan         = state["plan"]
    current_step = state["current_step"]

    # All steps done → synthesize
    if current_step >= len(plan):
        return "synthesize"

    step = plan[current_step]

    # Needs approval → HITL first
    if step.get("requires_approval"):
        return "hitl"

    # Safe step → execute directly
    return "execute"


def after_hitl(state: OrchestratorState):
    if state.get("hitl_decision") == "approved":
        return "execute"
    # Rejected — step already skipped in hitl_node, check if more steps
    if state["current_step"] >= len(state["plan"]):
        return "synthesize"
    return "route"    # check next step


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