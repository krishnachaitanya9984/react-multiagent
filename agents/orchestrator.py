from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from langsmith import Client, traceable
from datetime import datetime, timezone
from typing import TypedDict, Annotated
import operator
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from tools.search_tool import web_search
from tools.file_tool   import write_file, read_file, list_files, append_to_file
from tools.api_tool    import call_rest_api

ls_client = Client()

# ─────────────────────────────────────────
# 1. State
# ─────────────────────────────────────────
class AgentState(TypedDict):
    messages:        Annotated[list, operator.add]
    pending_tool:    str    # tool name waiting for approval
    pending_args:    dict   # tool args waiting for approval
    hitl_decision:   str    # "approved" | "rejected" | ""
    rejection_reason: str   # why human rejected (optional)

# ─────────────────────────────────────────
# 2. LLM + Tools
# ─────────────────────────────────────────

# Sensitive tools that require human approval
SENSITIVE_TOOLS = {"write_file", "append_to_file", "call_rest_api"}

all_tools = [web_search, write_file, read_file, list_files, append_to_file, call_rest_api]

#llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
llm = ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001"))
#llm = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), api_key=os.getenv("GROQ_API_KEY"))
llm_with_tools = llm.bind_tools(all_tools)

# ─────────────────────────────────────────
# 3. System Prompt
# ─────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful ReAct agent with these tools:
- web_search       : search the web for current information
- write_file       : save content/reports to a file        [requires approval]
- read_file        : read a previously saved file
- list_files       : list all saved files
- append_to_file   : add entries to an existing file       [requires approval]
- call_rest_api    : call any public REST API              [requires approval]

Tools marked [requires approval] will pause for human review before executing.
If a tool is rejected, acknowledge it and continue with what you can do."""

# ─────────────────────────────────────────
# 4. Nodes
# ─────────────────────────────────────────

@traceable(name="Agent Reasoning Node")
def agent_node(state: AgentState):
    messages = state["messages"]

    # If previous tool was rejected, inject that context
    if state.get("hitl_decision") == "rejected":
        reason = state.get("rejection_reason", "No reason given")
        messages = messages + [
            HumanMessage(content=f"The previous tool call was rejected by the human. Reason: '{reason}'. Please continue without that action.")
        ]

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm_with_tools.invoke(messages)

    # Custom log: track every reasoning step
    ls_client.create_run(
        name="Agent Reasoning Step",
        run_type="llm",
        inputs={"messages_count": len(messages)},
        outputs={
            "tool_calls": [tc["name"] for tc in response.tool_calls] if response.tool_calls else [],
            "has_final_answer": not bool(response.tool_calls),
        },
        project_name=os.getenv("LANGCHAIN_PROJECT"),
    )

    return {
        "messages": [response],
        "hitl_decision": "",        # reset after each agent step
        "rejection_reason": "",
    }


@traceable(name="HITL Approval Node")
def hitl_node(state: AgentState):
    """Pauses graph and waits for human approval on sensitive tools."""
    last_msg = state["messages"][-1]
    tool_call = last_msg.tool_calls[0]

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    # ── Pause here and ask human ──────────────────────────
    decision = interrupt({
        "question": f"Agent wants to run: '{tool_name}'",
        "tool_name": tool_name,
        "tool_args": tool_args,
        "prompt": "Type 'approve' to allow or 'reject [reason]' to deny",
    })

    # Parse decision
    decision_str = str(decision).strip().lower()
    if decision_str.startswith("reject"):
        parts  = decision_str.split(" ", 1)
        reason = parts[1] if len(parts) > 1 else "No reason provided"

        # Custom log: rejection event
        ls_client.create_run(
            name="HITL Decision",
            run_type="tool",
            inputs={"tool_name": tool_name, "tool_args": tool_args},
            outputs={"decision": "rejected", "reason": reason},
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )

        return {
            "hitl_decision":   "rejected",
            "rejection_reason": reason,
            "pending_tool":    tool_name,
            "pending_args":    tool_args,
        }

    # Custom log: approval event
    ls_client.create_run(
        name="HITL Decision",
        run_type="tool",
        inputs={"tool_name": tool_name, "tool_args": tool_args},
        outputs={"decision": "approved"},
        project_name=os.getenv("LANGCHAIN_PROJECT"),
    )

    return {
        "hitl_decision": "approved",
        "pending_tool":  tool_name,
        "pending_args":  tool_args,
    }


# ─────────────────────────────────────────
# 5. Routing Logic
# ─────────────────────────────────────────
def should_continue(state: AgentState):
    last = state["messages"][-1]
    if not (hasattr(last, "tool_calls") and last.tool_calls):
        return "end"

    tool_name = last.tool_calls[0]["name"]

    # Sensitive tool → go to HITL node first
    if tool_name in SENSITIVE_TOOLS:
        return "hitl"

    # Safe tool → run directly
    return "tools"


def after_hitl(state: AgentState):
    if state.get("hitl_decision") == "approved":
        return "tools"      # run the tool
    return "agent"          # skip tool, back to agent with rejection context


# ─────────────────────────────────────────
# 6. Build Graph
# ─────────────────────────────────────────
tool_node = ToolNode(all_tools)

# Checkpointer — saves state so graph can pause + resume
checkpointer = MemorySaver()

graph = StateGraph(AgentState)

graph.add_node("agent", agent_node)
graph.add_node("hitl",  hitl_node)
graph.add_node("tools", tool_node)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {"hitl": "hitl", "tools": "tools", "end": END}
)

graph.add_conditional_edges(
    "hitl",
    after_hitl,
    {"tools": "tools", "agent": "agent"}
)

graph.add_edge("tools", "agent")

react_agent = graph.compile(checkpointer=checkpointer)