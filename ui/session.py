# ui/session.py
import streamlit as st


# ─────────────────────────────────────────
# All session state keys and defaults
# in one place — add new keys here only
# ─────────────────────────────────────────
SESSION_DEFAULTS = {
    # Chat
    "messages":        [],
    "final_answer":    "",

    # Agent execution
    "agent_running":   False,
    "agent_triggered": False,
    "agent_status":    "idle",  # idle|planning|running|waiting_hitl|done

    # Plan tracking
    "plan":            [],
    "step_statuses":   {},      # step_index → pending|running|done|rejected|pending_approval

    # Activity log
    "agent_logs":      [],

    # HITL
    "hitl_pending":    False,
    "hitl_data":       {},
    "hitl_decision":   None,    # "approve" | "reject" | None
    "reject_reason":   "",

    # LangSmith / LangGraph
    "run_id":          None,
    "thread_id":       None,

    # Graph continuity across HITL reruns
    "graph_config":    None,
    "resume_command":  None,    # Command(resume=...) set after decision

    # User
    "user_id":         "user_streamlit",

    # Eval
    "eval_report":     None,

    # Add to SESSION_DEFAULTS:
    "hitl_processing": False,   # True while resume_run is executing
 
    "pending_decision": "",
    "pending_reason":   "",
}




def init():
    """Initialize all session state keys with defaults."""
    for k, v in SESSION_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_run():
    """Reset all per-run state before a new agent run."""
    keys_to_reset = [
        "agent_logs", "plan", "step_statuses",
        "hitl_pending", "hitl_data", "hitl_decision",
        "reject_reason", "final_answer", "agent_status",
        "run_id", "thread_id", "graph_config", "resume_command",
    ]
    defaults = SESSION_DEFAULTS
    for k in keys_to_reset:
        st.session_state[k] = (
            []    if isinstance(defaults[k], list)  else
            {}    if isinstance(defaults[k], dict)  else
            False if isinstance(defaults[k], bool)  else
            None  if defaults[k] is None            else
            defaults[k]
        )


# ── Typed getters (keeps app.py clean) ───────────────

def get_messages()      -> list:  return st.session_state.messages
def get_logs()          -> list:  return st.session_state.agent_logs
def get_plan()          -> list:  return st.session_state.plan
def get_step_statuses() -> dict:  return st.session_state.step_statuses
def is_running()        -> bool:  return st.session_state.agent_running
def is_hitl_pending()   -> bool:  return st.session_state.hitl_pending
def get_hitl_data()     -> dict:  return st.session_state.hitl_data
def get_status()        -> str:   return st.session_state.agent_status
def get_final_answer()  -> str:   return st.session_state.final_answer


# ── Typed setters ─────────────────────────────────────

def add_log(message: str, level: str = "info"):
    if "agent_logs" not in st.session_state:
        st.session_state.agent_logs = []
    st.session_state.agent_logs.append({
        "time":    __import__("datetime").datetime.now().strftime("%H:%M:%S"),
        "message": message,
        "level":   level,
    })

def add_message(role: str, content: str):
    if "messages" not in st.session_state:
        st.session_state.messages = []
    st.session_state.messages.append({
        "role":    role,
        "content": content,
        "time":    __import__("datetime").datetime.now().strftime("%H:%M:%S"),
    })

def set_plan(plan: list):
    st.session_state.plan          = plan
    st.session_state.step_statuses = {
        i: "pending" for i in range(len(plan))
    }

def set_step_status(index: int, status: str):
    if "step_statuses" not in st.session_state:
        st.session_state.step_statuses = {}
    st.session_state.step_statuses[index] = status

def set_hitl_processing(value: bool):
    st.session_state.hitl_processing = value

def set_hitl_pending(data: dict):
    st.session_state.hitl_pending = True
    st.session_state.hitl_data    = data
    st.session_state.agent_status = "waiting_hitl"

def clear_hitl():
    st.session_state.hitl_pending  = False
    st.session_state.hitl_data     = {}
    st.session_state.hitl_decision = None
    st.session_state.reject_reason = ""
    st.session_state.agent_status  = "running"

def set_final_answer(answer: str):
    st.session_state.final_answer  = answer
    st.session_state.agent_running = False
    st.session_state.agent_status  = "done"
    add_message("assistant", answer)
    add_log("Done — final answer ready", "done")
    # Mark remaining pending steps as done
    for i in st.session_state.step_statuses:
        if st.session_state.step_statuses[i] == "pending":
            st.session_state.step_statuses[i] = "done"