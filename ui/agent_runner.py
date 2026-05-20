# ui/agent_runner.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

import uuid
import streamlit as st
from datetime import datetime, timezone
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agents.orchestrator import react_agent, ls_client
import ui.session as session


def _make_config(thread_id: str) -> dict:
    """Build LangGraph run config."""
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "user_id":     st.session_state.get("user_id", "user_streamlit"),
            "environment": "streamlit",
            "version":     "step7-ui",
        },
        "tags":     ["streamlit", "step7"],
        "run_name": f"UI Run — {st.session_state.get('user_id', 'user_streamlit')}",
    }


def _open_langsmith_run(run_id: uuid.UUID, user_input: str):
    """Create parent run in LangSmith."""
    try:
        ls_client.create_run(
            id=run_id,
            name="Streamlit Agent Session",
            run_type="chain",
            inputs={"user_input": user_input},
            project_name=os.getenv("LANGCHAIN_PROJECT", "react-multiagent"),
        )
    except Exception:
        pass


def _close_langsmith_run(run_id: uuid.UUID, final_answer: str):
    """Close parent run in LangSmith."""
    try:
        ls_client.update_run(
            run_id,
            outputs={"final_answer": final_answer},
            end_time=datetime.now(timezone.utc),
        )
    except Exception:
        pass


def _process_node(node_name: str, node_data: dict):
    """
    Process a single graph node update.
    Updates session state via session.py setters.
    Returns True if graph is done.
    """
    if not isinstance(node_data, dict):
        return False

    # ── Plan node ─────────────────────────────────────
    if node_name == "plan" and node_data.get("plan"):
        plan = node_data["plan"]
        session.set_plan(plan)
        session.add_log(f"Plan ready: {len(plan)} steps", "plan")
        for s in plan:
            approval = " [needs approval]" if s.get("requires_approval") else ""
            session.add_log(
                f"Step {s['step']}: [{s['agent']}] {s['task'][:55]}{approval}",
                "plan"
            )
        st.session_state.agent_status = "running"

    # ── Execute node ──────────────────────────────────
    elif node_name == "execute":
        current = node_data.get("current_step", 1) - 1
        plan    = session.get_plan()
        if 0 <= current < len(plan):
            step_info  = plan[current]
            agent_type = step_info["agent"].replace("_agent", "")
            session.set_step_status(current, "done")
            session.add_log(
                f"[{step_info['agent']}] step {current + 1} complete",
                agent_type
            )

    # ── HITL node ─────────────────────────────────────
    elif node_name == "hitl":
        decision = node_data.get("hitl_decision", "")
        if decision == "approved":
            session.add_log("Approved — executing tool...", "info")
            statuses = session.get_step_statuses()
            for i in statuses:
                if statuses[i] == "pending_approval":
                    session.set_step_status(i, "running")
        elif decision == "rejected":
            reason = node_data.get("rejection_reason", "")
            session.add_log(f"Rejected — {reason}", "hitl")
            statuses = session.get_step_statuses()
            for i in statuses:
                if statuses[i] == "pending_approval":
                    session.set_step_status(i, "rejected")

    # ── Synthesize node ───────────────────────────────
    elif node_name == "synthesize" and node_data.get("final_answer"):
        session.set_final_answer(node_data["final_answer"])
        return True     # ← signal: graph is done

    return False


def start_run(user_input: str):
    """
    Entry point called by app.py when user submits a message.
    Runs the full agent graph synchronously, handling HITL
    pauses by saving state to session and returning — app.py
    rerenders and calls resume_run() after human decides.
    """
    session.reset_run()

    thread_id = str(uuid.uuid4())
    run_id    = uuid.uuid4()
    config    = _make_config(thread_id)

    st.session_state.thread_id    = thread_id
    st.session_state.run_id       = run_id
    st.session_state.graph_config = config
    st.session_state.agent_running = True
    st.session_state.agent_status  = "planning"

    _open_langsmith_run(run_id, user_input)
    session.add_log("Orchestrator starting...", "info")

    initial_state = {
        "messages":         [HumanMessage(content=user_input)],
        "user_input":       user_input,
        "plan":             [],
        "current_step":     0,
        "step_results":     [],
        "final_answer":     "",
        "hitl_decision":    "",
        "rejection_reason": "",
    }

    _stream_until_interrupt(initial_state, config, run_id)


def resume_run(decision: str, reason: str = ""):
    """Called after human HITL decision."""
    config = st.session_state.get("graph_config")
    run_id = st.session_state.get("run_id")

    # Keep agent_running=True — still working
    st.session_state.agent_running   = True
    st.session_state.hitl_processing = False

    session.clear_hitl()
    session.add_log(
        f"User {'approved' if decision == 'approve' else 'rejected: ' + reason}",
        "info" if decision == "approve" else "hitl"
    )

    if decision == "approve":
        resume_cmd = Command(resume="approve")
    else:
        resume_cmd = Command(resume=f"reject {reason or 'Rejected by user'}")

    _stream_until_interrupt(resume_cmd, config, run_id)

def _stream_until_interrupt(state, config: dict, run_id: uuid.UUID):
    """
    Core streaming loop.
    Runs until interrupt or completion.
    """
    for step in react_agent.stream(
        state, config=config, stream_mode="updates"
    ):
        node_name = list(step.keys())[0]
        node_data = step[node_name]

        print(f"[STREAM] node={node_name} keys={list(node_data.keys()) if isinstance(node_data, dict) else type(node_data)}")

        # ── HITL interrupt ────────────────────────────
        if node_name == "__interrupt__":
            interrupt_data = step["__interrupt__"][0].value

            # Mark pending step
            plan = session.get_plan()
            for i, s in enumerate(plan):
                if (s.get("agent") == interrupt_data.get("agent")
                        and session.get_step_statuses().get(i)
                        in ("pending", "running")):
                    session.set_step_status(i, "pending_approval")
                    break

            # ── Set HITL state atomically ─────────────
            # Keep agent_running=True so auto-refresh keeps firing
            st.session_state.agent_running = True    # ← do NOT set False
            session.set_hitl_pending(interrupt_data)
            session.add_log(
                f"Waiting for approval: "
                f"{interrupt_data.get('agent', '')} — "
                f"{interrupt_data.get('task', '')[:50]}",
                "hitl"
            )
            return   # return without touching agent_running

        # ── Normal node ───────────────────────────────
        done = _process_node(node_name, node_data)
        if done:
            _close_langsmith_run(run_id, session.get_final_answer())
            st.session_state.agent_running = False   # ← only set False when truly done
            return
    """
    Core streaming loop.
    Runs graph until interrupt or completion.
    """
    for step in react_agent.stream(
        state, config=config, stream_mode="updates"
    ):
        node_name = list(step.keys())[0]
        node_data = step[node_name]

        # ── Debug — print every node ──────────────────
        print(f"[STREAM] node={node_name} keys={list(node_data.keys()) if isinstance(node_data, dict) else type(node_data)}")

        # ── HITL interrupt ────────────────────────────
        if node_name == "__interrupt__":
            interrupt_data = step["__interrupt__"][0].value

            plan = session.get_plan()
            for i, s in enumerate(plan):
                if (s.get("agent") == interrupt_data.get("agent")
                        and session.get_step_statuses().get(i)
                        in ("pending", "running")):
                    session.set_step_status(i, "pending_approval")
                    break

            session.set_hitl_pending(interrupt_data)
            session.add_log(
                f"Waiting for approval: "
                f"{interrupt_data.get('agent', '')} — "
                f"{interrupt_data.get('task', '')[:50]}",
                "hitl"
            )
            return

        # ── Normal node ───────────────────────────────
        done = _process_node(node_name, node_data)
        if done:
            _close_langsmith_run(run_id, session.get_final_answer())
            return
    """
    Core streaming loop.
    Runs graph until interrupt or completion.
    On interrupt: saves state, sets hitl_pending → returns (app rerenders).
    On completion: sets final_answer → returns (app rerenders).
    """
    for step in react_agent.stream(
        state, config=config, stream_mode="updates"
    ):
        node_name = list(step.keys())[0]
        node_data = step[node_name]

        # ── HITL interrupt ────────────────────────────
        if node_name == "__interrupt__":
            interrupt_data = step["__interrupt__"][0].value

            # Mark the pending step
            plan = session.get_plan()
            for i, s in enumerate(plan):
                if (s.get("agent") == interrupt_data.get("agent")
                        and session.get_step_statuses().get(i)
                        in ("pending", "running")):
                    session.set_step_status(i, "pending_approval")
                    break

            session.set_hitl_pending(interrupt_data)
            session.add_log(
                f"Waiting for approval: "
                f"{interrupt_data.get('agent', '')} — "
                f"{interrupt_data.get('task', '')[:50]}",
                "hitl"
            )
            # Return here — app.py will rerender and show buttons
            return

        # ── Normal node ───────────────────────────────
        done = _process_node(node_name, node_data)
        if done:
            _close_langsmith_run(run_id, session.get_final_answer())
            return