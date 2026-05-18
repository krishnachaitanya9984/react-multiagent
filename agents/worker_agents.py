import sys, os
sys.stdout.reconfigure(encoding='utf-8')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langsmith import traceable
from typing import TypedDict, Annotated
import operator

from tools.search_tool import web_search
from tools.file_tool   import write_file, read_file, list_files, append_to_file
from tools.api_tool    import call_rest_api

WORKER_MODEL = os.getenv("WORKER_MODEL", "claude-haiku-4-5-20251001")

# ─────────────────────────────────────────
# Shared Worker State
# ─────────────────────────────────────────
class WorkerState(TypedDict):
    messages:  Annotated[list, operator.add]
    task:      str    # task assigned by orchestrator
    result:    str    # final result returned to orchestrator
    agent_name: str   # which worker this is

# ─────────────────────────────────────────
# Generic Worker Builder
# ─────────────────────────────────────────
def build_worker_agent(
    agent_name: str,
    tools: list,
    system_prompt: str,
):
    """Factory that builds a specialized worker agent graph."""

    llm = ChatAnthropic(model=WORKER_MODEL)
    llm_with_tools = llm.bind_tools(tools)

    @traceable(name=f"{agent_name} - Reasoning")
    def agent_node(state: WorkerState):
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=system_prompt)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: WorkerState):
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "continue"
        return "end"

    @traceable(name=f"{agent_name} - Extract Result")
    def extract_result(state: WorkerState):
        """Pull final answer out of last AI message."""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                return {"result": msg.content}
        return {"result": "No result produced."}

    tool_node = ToolNode(tools)
    graph     = StateGraph(WorkerState)

    graph.add_node("agent",          agent_node)
    graph.add_node("tools",          tool_node)
    graph.add_node("extract_result", extract_result)

    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": "extract_result"}
    )
    graph.add_edge("tools",          "agent")
    graph.add_edge("extract_result", END)

    return graph.compile()


# ─────────────────────────────────────────
# 3 Specialized Worker Agents
# ─────────────────────────────────────────

search_agent = build_worker_agent(
    agent_name="Search Agent",
    tools=[web_search],
    system_prompt="""You are a specialized web search agent.
Your ONLY job is to search the web and return well-summarized findings.
Always search before answering. Be concise and factual.
Return a clean summary of what you found."""
)

file_agent = build_worker_agent(
    agent_name="File Agent",
    tools=[write_file, read_file, list_files, append_to_file],
    system_prompt="""You are a specialized file management agent.
Your ONLY job is to read, write, list, or append files as instructed.
Always confirm what action you took and what file was affected.
Return the file content or confirmation of the operation."""
)

api_agent = build_worker_agent(
    agent_name="API Agent",
    tools=[call_rest_api],
    system_prompt="""You are a specialized REST API agent.
Your ONLY job is to make API calls and return parsed results.
Always return the relevant data from the API response clearly.
If the API call fails, explain why."""
)


# ─────────────────────────────────────────
# Helper: Run any worker with a task
# ─────────────────────────────────────────
@traceable(name="Run Worker Agent")
def run_worker(agent, agent_name: str, task: str) -> str:
    """Run a worker agent with a task and return its result."""
    print(f"\n  --> [{agent_name}] Task: {task[:80]}...")

    state = {
        "messages":   [HumanMessage(content=task)],
        "task":       task,
        "result":     "",
        "agent_name": agent_name,
    }

    final = agent.invoke(state)
    result = final.get("result", "No result.")

    print(f"  <-- [{agent_name}] Done: {result[:100]}...")
    return result