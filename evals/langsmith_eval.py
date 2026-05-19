# evals/langsmith_eval.py
import sys
import os, uuid, json
sys.stdout.reconfigure(encoding='utf-8')
# Add project root to Python path so 'agents', 'tools', 'evals' are all findable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from agents.orchestrator import react_agent, ls_client
from evals.eval_dataset  import EVAL_DATASET
from evals.evaluators    import (
    exact_match_evaluator,
    llm_judge_evaluator,
    process_evaluator,
)
from datetime import datetime, timezone
import time as time_module

# ─────────────────────────────────────────
# Auto-approve HITL for evals
# (no human sitting at keyboard during eval)
# ─────────────────────────────────────────
EVAL_HITL_POLICY = "approve"   # change to "reject" to test rejection handling


def run_eval_case(eval_case: dict) -> dict:
    """Run a single eval case and return scored results."""

    print(f"\n{'='*60}")
    print(f"[EVAL] {eval_case['id']} — {eval_case['scenario']}")
    print(f"Input: {eval_case['input'][:80]}...")
    print(f"{'='*60}")

    run_id    = uuid.uuid4()
    thread_id = str(uuid.uuid4())
    config    = {
        "configurable": {"thread_id": thread_id},
        "metadata": {
            "eval_id":   eval_case["id"],
            "scenario":  eval_case["scenario"],
            "eval_run":  True,
        },
        "tags":     ["eval", eval_case["scenario"]],
        "run_name": f"Eval — {eval_case['id']}",
    }

    # Log eval run to LangSmith
    try:
        ls_client.create_run(
            id=run_id,
            name=f"Eval: {eval_case['id']}",
            run_type="chain",
            inputs={
                "user_input": eval_case["input"],
                "scenario":   eval_case["scenario"],
            },
            project_name=os.getenv("LANGCHAIN_PROJECT"),
        )
    except Exception as e:
        print(f"  [WARNING] LangSmith logging failed: {e}")

    state = {
        "messages":         [HumanMessage(content=eval_case["input"])],
        "user_input":       eval_case["input"],
        "plan":             [],
        "current_step":     0,
        "step_results":     [],
        "final_answer":     "",
        "hitl_decision":    "",
        "rejection_reason": "",
    }

    final_answer   = ""
    plan           = []
    step_results   = []
    hitl_decisions = []

    # ── Phase timing ──────────────────────────────────────
    timings = {
        "plan_ms":       0,
        "execute_ms":    0,
        "synthesize_ms": 0,
        "total_ms":      0,
    }

    total_start = time_module.time()
    phase_start = time_module.time()

    # ── Run the agent ─────────────────────────────────────
    while True:
        interrupted = False

        for step in react_agent.stream(state, config=config, stream_mode="updates"):
            node_name = list(step.keys())[0]
            node_data = step[node_name]

            # Auto-handle HITL during evals
            if node_name == "__interrupt__":
                interrupted    = True
                interrupt_data = step["__interrupt__"][0].value
                decision       = EVAL_HITL_POLICY

                print(f"  [EVAL-HITL] Auto-{decision}: {interrupt_data.get('task','')[:50]}")
                hitl_decisions.append(decision)
                state = Command(resume=decision)
                break

            if not isinstance(node_data, dict):
                continue

            # ── Capture per-phase timings ─────────────────
            if node_name == "plan":
                if node_data.get("plan"):
                    plan = node_data["plan"]
                timings["plan_ms"] = int((time_module.time() - phase_start) * 1000)
                phase_start = time_module.time()
                print(f"  [TIMING] plan_node: {timings['plan_ms']}ms")

            elif node_name == "execute":
                if node_data.get("step_results"):
                    step_results = node_data["step_results"]
                step_ms = int((time_module.time() - phase_start) * 1000)
                timings["execute_ms"] += step_ms
                phase_start = time_module.time()
                print(f"  [TIMING] execute_node: {step_ms}ms (total execute: {timings['execute_ms']}ms)")

            elif node_name == "synthesize":
                if node_data.get("final_answer"):
                    final_answer = node_data["final_answer"]
                    print(f"  [ANSWER] {final_answer[:100]}...")
                timings["synthesize_ms"] = int((time_module.time() - phase_start) * 1000)
                phase_start = time_module.time()
                print(f"  [TIMING] synthesize_node: {timings['synthesize_ms']}ms")

        if not interrupted:
            break

    timings["total_ms"] = int((time_module.time() - total_start) * 1000)

    print(f"\n  [TIMING BREAKDOWN]")
    print(f"    Plan       : {timings['plan_ms']}ms")
    print(f"    Execute    : {timings['execute_ms']}ms")
    print(f"    Synthesize : {timings['synthesize_ms']}ms")
    overhead = timings["total_ms"] - timings["plan_ms"] - timings["execute_ms"] - timings["synthesize_ms"]
    print(f"    Overhead   : {overhead}ms  (routing, HITL, logging)")
    print(f"    Total      : {timings['total_ms']}ms")

    # ── Run all 3 evaluators ──────────────────────────────
    print(f"\n  [EVALUATING]...")
    eval_start = time_module.time()

    exact_scores   = exact_match_evaluator(
        run_id, final_answer, plan, eval_case["expected"]
    )
    judge_scores = llm_judge_evaluator(
        run_id, eval_case["input"], final_answer, eval_case["eval_criteria"],
        step_results=step_results      # ← pass execution evidence to judge
    )
    process_scores = process_evaluator(
        run_id, plan, step_results, hitl_decisions
    )

    timings["eval_ms"] = int((time_module.time() - eval_start) * 1000)
    print(f"  [TIMING] evaluators: {timings['eval_ms']}ms")

    # ── Composite score ───────────────────────────────────
    composite = round((
        exact_scores["overall_exact_match"]     * 0.35 +
        judge_scores["overall"]                 * 0.45 +
        process_scores["overall_process_score"] * 0.20
    ), 3)

    result = {
        "eval_id":         eval_case["id"],
        "scenario":        eval_case["scenario"],
        "composite_score": composite,
        "exact_match":     exact_scores["overall_exact_match"],
        "llm_judge":       judge_scores["overall"],
        "process":         process_scores["overall_process_score"],
        "latency_ms":      timings["total_ms"],
        "timings":         timings,
        "details": {
            "exact":   exact_scores,
            "judge":   judge_scores,
            "process": process_scores,
        }
    }

    # Log to LangSmith
    try:
        ls_client.create_feedback(
            run_id=run_id,
            key="composite_score",
            score=composite,
            comment=f"exact={exact_scores['overall_exact_match']} judge={judge_scores['overall']} process={process_scores['overall_process_score']}",
        )
        ls_client.create_feedback(
            run_id=run_id,
            key="latency_ms",
            score=min(1.0, 10000 / max(timings["total_ms"], 1)),  # score drops as latency grows past 10s
            comment=f"plan={timings['plan_ms']}ms execute={timings['execute_ms']}ms synthesize={timings['synthesize_ms']}ms",
        )
        ls_client.update_run(
            run_id,
            outputs={
                "final_answer":    final_answer,
                "composite_score": composite,
                "latency_ms":      timings["total_ms"],
                "timings":         timings,
            },
            end_time=datetime.now(timezone.utc),
        )
    except Exception as e:
        print(f"  [WARNING] LangSmith update failed: {e}")

    print(f"\n  [SCORES] composite={composite} | exact={exact_scores['overall_exact_match']} | judge={judge_scores['overall']} | process={process_scores['overall_process_score']}")
    return result

def run_full_eval_suite(scenarios: list = None):
    """Run all eval cases and print a summary report."""

    dataset  = EVAL_DATASET
    if scenarios:
        dataset = [e for e in EVAL_DATASET if e["scenario"] in scenarios]

    print(f"\n{'#'*60}")
    print(f"  RUNNING EVAL SUITE — {len(dataset)} cases")
    print(f"  HITL Policy: {EVAL_HITL_POLICY}")
    print(f"{'#'*60}")

    all_results = []
    for eval_case in dataset:
        result = run_eval_case(eval_case)
        all_results.append(result)

    # ── Summary Report ────────────────────────────────────
    print(f"\n{'#'*60}")
    print(f"  EVAL SUMMARY REPORT")
    print(f"{'#'*60}")
    print(f"  {'ID':<12} {'Scenario':<28} {'Composite':>9} {'Exact':>7} {'Judge':>7} {'Process':>8} {'ms':>6}")
    print(f"  {'-'*80}")

    for r in all_results:
        status = "[PASS]" if r["composite_score"] >= 0.7 else "[FAIL]"
        print(
            f"  {status} {r['eval_id']:<10} {r['scenario']:<28} "
            f"{r['composite_score']:>8.2f}  "
            f"{r['exact_match']:>6.2f}  "
            f"{r['llm_judge']:>6.2f}  "
            f"{r['process']:>7.2f}  "
            f"{r['latency_ms']:>5}ms"
        )

    avg_composite = sum(r["composite_score"] for r in all_results) / len(all_results)
    avg_latency   = sum(r["latency_ms"]      for r in all_results) / len(all_results)

    print(f"  {'-'*80}")
    print(f"  {'AVERAGE':<40} {avg_composite:>8.2f}")
    print(f"  Avg Latency: {avg_latency:.0f}ms")
    print(f"  Pass Rate  : {sum(1 for r in all_results if r['composite_score'] >= 0.7)}/{len(all_results)}")

    # Save report to file
    report_path = "agent_files/eval_report.json"
    os.makedirs("agent_files", exist_ok=True)
    with open(report_path, "w", encoding='utf-8') as f:
        json.dump({
            "timestamp":     datetime.now(timezone.utc).isoformat(),
            "total_cases":   len(all_results),
            "avg_composite": avg_composite,
            "avg_latency_ms": avg_latency,
            "results":       all_results,
        }, f, indent=2)

    print(f"\n  [SAVED] Full report: {report_path}")
    return all_results


if __name__ == "__main__":
    # Run all scenarios
    run_full_eval_suite()
    #run_full_eval_suite(scenarios=["api_call"])
    #run_full_eval_suite(scenarios=["multi_step_search_and_save"])

    # Or run specific scenarios only:
    # run_full_eval_suite(scenarios=["happy_path_search", "edge_case_vague"])