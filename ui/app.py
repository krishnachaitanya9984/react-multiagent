# ui/app.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

import json
import time as time_module
import streamlit as st
import ui.session as session
from ui.agent_runner import start_run, resume_run

st.set_page_config(
    page_title="ReAct Multi-Agent System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .hitl-box {
        background: #2d1b1b;
        border: 2px solid #ef4444;
        border-radius: 10px;
        padding: 16px;
        margin: 10px 0;
    }
    .user-bubble {
        background: #1e3a5f;
        border-radius: 12px 12px 2px 12px;
        padding: 10px 14px;
        margin: 6px 0;
    }
    .agent-bubble {
        background: #1e2d1e;
        border-radius: 12px 12px 12px 2px;
        padding: 10px 14px;
        margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Init session ──────────────────────────────────────
session.init()


# ─────────────────────────────────────────
# Render helpers
# ─────────────────────────────────────────
def render_chat():
    messages = session.get_messages()
    if not messages:
        st.markdown("*Send a message to start the agent.*")
        return
    for msg in messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-bubble">👤 {msg["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="agent-bubble">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True
            )


def render_plan():
    plan     = session.get_plan()
    statuses = session.get_step_statuses()
    if not plan:
        return
    st.markdown("**Execution Plan**")
    agent_icons  = {
        "search_agent": "🔵",
        "file_agent":   "🟢",
        "api_agent":    "🟡",
    }
    status_icons = {
        "pending":          "⏳",
        "running":          "⚙️",
        "done":             "✅",
        "rejected":         "❌",
        "pending_approval": "⏸️",
    }
    for i, step in enumerate(plan):
        status      = statuses.get(i, "pending")
        agent_icon  = agent_icons.get(step["agent"], "⚪")
        status_icon = status_icons.get(status, "⏳")
        approval    = " *(needs approval)*" if step.get("requires_approval") else ""
        st.markdown(
            f"{status_icon} **Step {step['step']}** {agent_icon} "
            f"`{step['agent']}`{approval}  \n"
            f"  _{step['task'][:60]}_"
        )
    st.markdown("---")


def render_logs():
    level_icons = {
        "info":   "ℹ️",
        "plan":   "📋",
        "search": "🔍",
        "file":   "📁",
        "api":    "🌐",
        "hitl":   "⏸️",
        "done":   "✅",
    }
    logs = session.get_logs()
    if not logs:
        st.markdown("*Activity will appear here...*")
        return
    for log in reversed(logs):
        icon = level_icons.get(log["level"], "•")
        st.markdown(f"`{log['time']}` {icon} {log['message']}")


def render_eval_dashboard():
    path = "agent_files/eval_report.json"
    if not os.path.exists(path):
        st.info("No eval report found. Run `python -m evals.langsmith_eval`")
        return
    with open(path, "r", encoding="utf-8") as f:
        report = json.load(f)
    results = report.get("results", [])
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Avg Score",   f"{report.get('avg_composite', 0):.2f}")
    with m2:
        passes = sum(1 for r in results if r["composite_score"] >= 0.7)
        st.metric("Pass Rate",   f"{passes}/{len(results)}")
    with m3:
        avg_lat = report.get("avg_latency_ms", 0)
        st.metric("Avg Latency", f"{avg_lat / 1000:.1f}s")
    with m4:
        st.metric("Last Run",    report.get("timestamp", "")[:10])
    st.markdown("**Scenario Results**")
    for r in results:
        composite = r["composite_score"]
        badge     = "🟢" if composite >= 0.85 else "🟡" if composite >= 0.70 else "🔴"
        c1, c2, c3, c4, c5, c6 = st.columns([2, 3, 1, 1, 1, 1])
        with c1: st.markdown(f"`{r['eval_id']}`")
        with c2: st.markdown(r["scenario"])
        with c3: st.markdown(f"{badge} **{composite:.2f}**")
        with c4: st.markdown(f"E:`{r['exact_match']:.2f}`")
        with c5: st.markdown(f"J:`{r['llm_judge']:.2f}`")
        with c6: st.markdown(f"`{r['latency_ms'] // 1000}s`")


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ReAct Multi-Agent")
    st.markdown("---")
    st.session_state.user_id = st.text_input(
        "User ID", value=st.session_state.get("user_id", "user_streamlit")
    )
    st.markdown("### Agent Team")
    st.markdown("""
    🔵 **Search Agent** — Tavily web search
    🟢 **File Agent** — Read / write files
    🟡 **API Agent** — REST API calls
    """)
    st.markdown("---")
    st.markdown("### Quick Prompts")
    quick_prompts = [
        "Search for top AI frameworks in 2025",
        "Search LangGraph features and save to report.txt",
        "Call https://api.github.com/repos/langchain-ai/langgraph and show stars",
        "Search for Python best practices and save to python_tips.txt",
    ]
    for prompt in quick_prompts:
        if st.button(prompt[:45] + "...", use_container_width=True):
            st.session_state["quick_prompt"] = prompt
    st.markdown("---")
    if st.button("Clear Chat", use_container_width=True):
        session.reset_run()
        st.session_state.messages = []
        st.rerun()
    status_labels = {
        "idle":         "⚪ Idle",
        "planning":     "🔄 Planning...",
        "running":      "⚙️ Running...",
        "waiting_hitl": "⏸️ Waiting for approval",
        "done":         "✅ Done",
    }
    st.markdown(
        f"**Status:** "
        f"{status_labels.get(session.get_status(), '⚪ Idle')}"
    )
    st.markdown("[View in LangSmith](https://smith.langchain.com) ↗")


# ─────────────────────────────────────────
# Main Layout
# ─────────────────────────────────────────
col_chat, col_activity = st.columns([1, 1], gap="medium")

with col_chat:
    st.markdown("### Chat")

    with st.container(height=400):
        render_chat()

    # ── HITL approval box ─────────────────────────────
    if session.is_hitl_pending():
        hitl = session.get_hitl_data()
        st.markdown(
            f"""<div class="hitl-box">
            <b>⏸️ APPROVAL NEEDED</b><br>
            <b>Agent:</b> {hitl.get('agent', '')}<br>
            <b>Task:</b>  {hitl.get('task',  '')}<br>
            </div>""",
            unsafe_allow_html=True
        )
        reason = st.text_input(
            "Rejection reason (optional)",
            placeholder="Why are you rejecting?",
            key="reject_input"
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                "✅ Approve",
                use_container_width=True,
                type="primary",
                key="btn_approve",
            ):
                # Clear HITL immediately so buttons vanish on rerun
                st.session_state.hitl_pending  = False
                st.session_state.hitl_decision = "approve"
                st.rerun()
        with c2:
            if st.button(
                "❌ Reject",
                use_container_width=True,
                key="btn_reject",
            ):
                st.session_state.hitl_pending  = False
                st.session_state.hitl_decision = "reject"
                st.session_state.reject_reason = reason
                st.rerun()

    # ── Chat input ────────────────────────────────────
    user_input = st.chat_input(
        "Ask the agent...",
        disabled=session.is_hitl_pending(),
    )
    if "quick_prompt" in st.session_state:
        user_input = st.session_state.pop("quick_prompt")

    # New message → start agent
    if user_input:
        session.add_message("user", user_input)
        session.reset_run()
        st.session_state.pending_input = user_input
        st.rerun()


with col_activity:
    st.markdown("### Agent Activity")
    render_plan()
    st.markdown("**Activity Log**")
    with st.container(height=350):
        render_logs()


# ─────────────────────────────────────────
# Agent execution — synchronous on main thread
# All st.rerun() calls keep UI fresh
# ─────────────────────────────────────────

# ── Case 1: New user message ──────────────────────────
if st.session_state.get("pending_input"):
    user_input = st.session_state.pop("pending_input")
    with st.spinner("Agent is thinking..."):
        start_run(user_input)   # runs until interrupt or done
    st.rerun()                  # rerender with results / HITL box

# ── Case 2: HITL decision made ────────────────────────
if st.session_state.get("hitl_decision"):
    decision = st.session_state.pop("hitl_decision")
    reason   = st.session_state.pop("reject_reason", "")
    with st.spinner("Resuming agent..."):
        resume_run(decision, reason)   # runs until next interrupt or done
    st.rerun()                         # rerender with results / next HITL


# ─────────────────────────────────────────
# Eval Dashboard
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("### Eval Dashboard")
render_eval_dashboard()