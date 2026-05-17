from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from agents.orchestrator import react_agent, ls_client
from datetime import datetime, timezone
import os, uuid

def run_agent(user_input: str, user_id: str = "user_001"):
    thread_id  = str(uuid.uuid4())
    # ── Generate run ID ourselves so we never depend on API response ──
    run_id     = uuid.uuid4()

    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "user_id":     user_id,
            "environment": "development",
            "version":     "step4-hitl",
        },
        "tags": ["hitl", "step4"],
        "run_name": f"HITL Run — {user_id}",
    }

    print(f"\n{'='*55}")
    print(f"USER : {user_input}")
    print(f"{'='*55}")

    # ── Create parent run with explicit ID ────────────────
    try:
        ls_client.create_run(
            id=run_id,                          # ← we control the ID
            name="Full Agent Session",
            run_type="chain",
            inputs={"user_input": user_input, "user_id": user_id},
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )
        langsmith_enabled = True
    except Exception as e:
        print(f"⚠️  LangSmith logging unavailable: {e}")
        langsmith_enabled = False

    state        = {"messages": [HumanMessage(content=user_input)]}
    final_answer = ""

    while True:
        interrupted = False

        for step in react_agent.stream(state, config=config, stream_mode="updates"):
            node_name = list(step.keys())[0]
            node_data = step[node_name]

            # ── HITL pause ────────────────────────────────
            if node_name == "__interrupt__":
                interrupted    = True
                interrupt_data = step["__interrupt__"][0].value

                print(f"\n⏸️  HUMAN APPROVAL NEEDED")
                print(f"   Tool : {interrupt_data['tool_name']}")
                print(f"   Args : {interrupt_data['tool_args']}")
                print(f"   → Type 'approve' or 'reject <reason>'")

                human_input = input("   Your decision: ").strip()
                state = Command(resume=human_input)
                break

            # ── Safe message extraction ───────────────────
            if not isinstance(node_data, dict) or "messages" not in node_data:
                continue

            messages = node_data["messages"]
            if not messages:
                continue

            last_msg = messages[-1]

            # ── Agent node ────────────────────────────────
            if node_name == "agent":
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    tc = last_msg.tool_calls[0]
                    print(f"\n🔧 TOOL CALL : {tc['name']}")
                    print(f"   Args      : {tc['args']}")
                else:
                    final_answer = last_msg.content
                    print(f"\n🤖 FINAL ANSWER:\n{final_answer}")

            # ── Tool node ─────────────────────────────────
            elif node_name == "tools":
                print(f"\n👁️  OBSERVED  : {str(last_msg.content)[:200]}...")

            # ── HITL node ─────────────────────────────────
            elif node_name == "hitl":
                decision = node_data.get("hitl_decision", "")
                if decision == "rejected":
                    reason = node_data.get("rejection_reason", "")
                    print(f"\n❌ REJECTED  : {reason}")
                elif decision == "approved":
                    print(f"\n✅ APPROVED  — running tool...")

        if not interrupted:
            break

    # ── Close LangSmith run safely ────────────────────────
    if langsmith_enabled:
        try:
            ls_client.update_run(
                run_id,
                outputs={"final_answer": final_answer},
                end_time=datetime.now(timezone.utc),
            )
            ls_client.create_feedback(
                run_id=run_id,
                key="hitl_completed",
                score=1.0,
                comment=f"Session completed for user {user_id}",
            )
            print(f"\n📊 Logged to LangSmith — run: {run_id}")
        except Exception as e:
            print(f"⚠️  LangSmith update failed: {e}")

    print(f"🧵 Thread ID: {thread_id}")
    return final_answer


if __name__ == "__main__":
    # Test 1 — approve the write_file
    run_agent(
        "Search for the latest LangGraph features and save a summary to 'lg_summary.txt'",
        user_id="user_001"
    )

    # Test 2 — try rejecting the API call
    run_agent(
        "Call https://api.github.com/repos/langchain-ai/langgraph and save the star count to 'github_stats.txt'",
        user_id="user_001"
    )