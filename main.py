import sys
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from agents.orchestrator import react_agent, ls_client
from datetime import datetime, timezone
import os, uuid

def run_agent(user_input: str, user_id: str = "user_001"):
    thread_id = str(uuid.uuid4())
    run_id    = uuid.uuid4()

    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "user_id":     user_id,
            "environment": "development",
            "version":     "step5-multiagent",
        },
        "tags":     ["multi-agent", "step5"],
        "run_name": f"Multi-Agent Run — {user_id}",
    }

    print(f"\n{'='*55}")
    print(f"USER : {user_input}")
    print(f"{'='*55}")

    # Log parent run
    try:
        ls_client.create_run(
            id=run_id,
            name="Multi-Agent Session",
            run_type="chain",
            inputs={"user_input": user_input, "user_id": user_id},
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )
        langsmith_enabled = True
    except Exception as e:
        print(f"[WARNING] LangSmith unavailable: {e}")
        langsmith_enabled = False

    state        = {
        "messages":         [HumanMessage(content=user_input)],
        "user_input":       user_input,
        "plan":             [],
        "current_step":     0,
        "step_results":     [],
        "final_answer":     "",
        "hitl_decision":    "",
        "rejection_reason": "",
    }
    final_answer = ""

    while True:
        interrupted = False

        for step in react_agent.stream(state, config=config, stream_mode="updates"):
            node_name = list(step.keys())[0]
            node_data = step[node_name]

            # HITL pause
            if node_name == "__interrupt__":
                interrupted    = True
                interrupt_data = step["__interrupt__"][0].value

                print(f"\n[PAUSE] APPROVAL NEEDED")
                print(f"  Agent : {interrupt_data.get('agent', '')}")
                print(f"  Task  : {interrupt_data.get('task', '')}")
                print(f"  --> Type 'approve' or 'reject <reason>'")

                human_input = input("  Your decision: ").strip()
                state = Command(resume=human_input)
                break

            if not isinstance(node_data, dict):
                continue

            # Show synthesized final answer
            if node_name == "synthesize" and node_data.get("final_answer"):
                final_answer = node_data["final_answer"]

        if not interrupted:
            break

    # Close LangSmith run
    if langsmith_enabled:
        try:
            ls_client.update_run(
                run_id,
                outputs={"final_answer": final_answer},
                end_time=datetime.now(timezone.utc),
            )
            ls_client.create_feedback(
                run_id=run_id,
                key="session_completed",
                score=1.0,
                comment=f"Multi-agent session done for {user_id}",
            )
        except Exception as e:
            print(f"[WARNING] LangSmith update failed: {e}")

    print(f"\n[LANGSMITH] Thread: {thread_id}")
    return final_answer


if __name__ == "__main__":
    # Test 1 — uses Search Agent + File Agent (HITL on file write)
    run_agent(
        "Search for the top 3 benefits of multi-agent AI systems "
        "and save a summary report to 'multi_agent_report.txt'",
        user_id="user_001"
    )

    # Test 2 — uses Search Agent + API Agent + File Agent
    run_agent(
        "Search for what LangGraph is, then call the GitHub API "
        "https://api.github.com/repos/langchain-ai/langgraph to get its stats, "
        "and save both findings to 'langgraph_full_report.txt'",
        user_id="user_001"
    )