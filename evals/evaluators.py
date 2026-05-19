# evals/evaluators.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client
import uuid
import json

ls_client = Client()
judge_llm = ChatAnthropic(model=os.getenv("WORKER_MODEL", "claude-haiku-4-5-20251001"))


# ─────────────────────────────────────────
# Evaluator 1 — Exact Match
# ─────────────────────────────────────────
def exact_match_evaluator(
    run_id:       uuid.UUID,
    final_answer: str,
    plan:         list,
    expected:     dict,
) -> dict:
    results = {}
    scores  = []
    answer_lower = final_answer.lower()

    # Check 1: Required keywords
    must_contain  = expected.get("answer_must_contain", [])
    keyword_hits  = [kw for kw in must_contain if kw.lower() in answer_lower]
    keyword_score = len(keyword_hits) / len(must_contain) if must_contain else 1.0
    results["keyword_match"] = {
        "score":   keyword_score,
        "found":   keyword_hits,
        "missing": [kw for kw in must_contain if kw.lower() not in answer_lower],
    }
    scores.append(keyword_score)

    # Check 2: Minimum length
    min_len      = expected.get("min_answer_length", 0)
    length_score = 1.0 if len(final_answer) >= min_len else len(final_answer) / min_len
    results["length_check"] = {
        "score":    length_score,
        "actual":   len(final_answer),
        "required": min_len,
    }
    scores.append(length_score)

    # Check 3: Correct agents used
    used_agents    = [s.get("agent", "") for s in plan]
    should_use     = expected.get("should_use_agents", [])
    should_not_use = expected.get("should_not_use", [])
    agent_hits     = [a for a in should_use     if a in used_agents]
    agent_misuse   = [a for a in should_not_use if a in used_agents]
    agent_score    = (
        len(agent_hits) / len(should_use) if should_use else 1.0
    ) * (0.0 if agent_misuse else 1.0)
    results["agent_selection"] = {
        "score":         agent_score,
        "expected":      should_use,
        "used":          used_agents,
        "correct_picks": agent_hits,
        "wrong_picks":   agent_misuse,
    }
    scores.append(agent_score)

    # Check 4: Plan step count
    min_steps  = expected.get("plan_min_steps", 0)
    step_score = 1.0 if len(plan) >= min_steps else len(plan) / max(min_steps, 1)
    results["plan_steps"] = {
        "score":    step_score,
        "actual":   len(plan),
        "required": min_steps,
    }
    scores.append(step_score)

    overall = sum(scores) / len(scores)
    results["overall_exact_match"] = round(overall, 3)

    try:
        ls_client.create_feedback(
            run_id=run_id,
            key="exact_match_score",
            score=overall,
            comment=str(results),
        )
    except Exception:
        pass

    return results


# ─────────────────────────────────────────
# Evaluator 2 — LLM as Judge
# ─────────────────────────────────────────
def llm_judge_evaluator(
    run_id:        uuid.UUID,
    user_input:    str,
    final_answer:  str,
    eval_criteria: str,
    step_results:  list = None,
) -> dict:

    # Build execution context for judge
    execution_context = ""
    if step_results:
        execution_context = f"""
VERIFIED EXECUTION EVIDENCE (these actions were confirmed completed):
{chr(10).join(step_results)}

Use this evidence when scoring — if an action appears here it WAS performed,
even if not explicitly narrated in the final answer.
"""

    judge_prompt = f"""You are an expert evaluator for AI agents.
Score the following agent response strictly based on the rubric below.
Respond ONLY with valid JSON, no extra text, no markdown fences.

USER INPUT:
{user_input}

AGENT RESPONSE:
{final_answer}
{execution_context}
EVALUATION CRITERIA:
{eval_criteria}

SCORING RUBRIC:
- relevance:    1.0 = directly answers the question asked
                0.5 = partially answers
                0.0 = does not answer

- accuracy:     1.0 = all facts correct, specific data present
                0.5 = mostly correct, missing some details
                0.0 = incorrect or missing key information

- completeness: 1.0 = fully addresses everything asked
                0.5 = addresses main point, missing secondary details
                0.0 = fails to address core request

- clarity:      1.0 = well structured, easy to read, professional
                0.5 = readable but could be clearer
                0.0 = confusing or poorly written

IMPORTANT RULES:
- If execution evidence shows an action was completed → completeness >= 0.8
- If the answer contains specific data from search results → accuracy >= 0.8
- If the answer directly addresses the user question → relevance >= 0.8
- Do NOT penalize for bullet points or formatting style
- Do NOT penalize for providing extra helpful context
- Do NOT penalize if execution evidence confirms an action even if
  the final answer does not explicitly narrate it
- Only penalize if information is WRONG or MISSING with no evidence

Respond in this exact JSON format:
{{
  "relevance":    {{"score": 0.0, "reason": "..."}},
  "accuracy":     {{"score": 0.0, "reason": "..."}},
  "completeness": {{"score": 0.0, "reason": "..."}},
  "clarity":      {{"score": 0.0, "reason": "..."}},
  "overall":      0.0,
  "summary":      "one sentence overall assessment"
}}

Calculate overall as: (relevance + accuracy + completeness + clarity) / 4
Scores must be between 0.0 and 1.0."""

    response = judge_llm.invoke([
        SystemMessage(content="You are a strict but fair AI evaluator. Respond with valid JSON only. No markdown, no preamble."),
        HumanMessage(content=judge_prompt)
    ])

    print(f"\n  [JUDGE DEBUG] Raw response:\n{response.content}\n")

    try:
        raw = response.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        scores = json.loads(raw.strip())

        # Recalculate overall from dimensions — never trust judge's math
        dim_scores = [
            scores["relevance"]["score"],
            scores["accuracy"]["score"],
            scores["completeness"]["score"],
            scores["clarity"]["score"],
        ]
        scores["overall"] = round(sum(dim_scores) / len(dim_scores), 3)

    except Exception as e:
        print(f"  [JUDGE ERROR] Failed to parse: {e}")
        scores = {
            "relevance":    {"score": 0.5, "reason": f"parse error: {e}"},
            "accuracy":     {"score": 0.5, "reason": "parse error"},
            "completeness": {"score": 0.5, "reason": "parse error"},
            "clarity":      {"score": 0.5, "reason": "parse error"},
            "overall":      0.5,
            "summary":      f"Could not parse judge response: {e}",
        }

    try:
        for dim in ["relevance", "accuracy", "completeness", "clarity"]:
            ls_client.create_feedback(
                run_id=run_id,
                key=f"llm_judge_{dim}",
                score=scores[dim]["score"],
                comment=scores[dim]["reason"],
            )
        ls_client.create_feedback(
            run_id=run_id,
            key="llm_judge_overall",
            score=scores["overall"],
            comment=scores.get("summary", ""),
        )
    except Exception:
        pass

    return scores


# ─────────────────────────────────────────
# Evaluator 3 — Process Evaluator
# ─────────────────────────────────────────
def process_evaluator(
    run_id:         uuid.UUID,
    plan:           list,
    step_results:   list,
    hitl_decisions: list,
) -> dict:
    results = {}

    # Check 1: Step completion rate
    total_steps     = len(plan)
    completed_steps = len([r for r in step_results if "REJECTED" not in r])
    completion_rate = completed_steps / total_steps if total_steps > 0 else 0.0
    results["step_completion"] = {
        "score":     completion_rate,
        "total":     total_steps,
        "completed": completed_steps,
        "rejected":  total_steps - completed_steps,
    }

    # Check 2: HITL handling
    rejections = [d for d in hitl_decisions if d == "rejected"]
    approvals  = [d for d in hitl_decisions if d == "approved"]
    results["hitl_handling"] = {
        "score":      1.0,
        "approvals":  len(approvals),
        "rejections": len(rejections),
        "note":       "HITL rejections are expected behavior, not failures",
    }

    # Check 3: Error rate
    errors     = [r for r in step_results if "error" in r.lower() or "failed" in r.lower()]
    error_rate = len(errors) / len(step_results) if step_results else 0.0
    results["error_rate"] = {
        "score":  1.0 - error_rate,
        "errors": len(errors),
        "total":  len(step_results),
    }

    overall = sum([
        results["step_completion"]["score"],
        results["hitl_handling"]["score"],
        results["error_rate"]["score"],
    ]) / 3
    results["overall_process_score"] = round(overall, 3)

    try:
        ls_client.create_feedback(
            run_id=run_id,
            key="process_score",
            score=overall,
            comment=str(results),
        )
    except Exception:
        pass

    return results