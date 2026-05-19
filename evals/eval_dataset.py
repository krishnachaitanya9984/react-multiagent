# evals/eval_dataset.py

EVAL_DATASET = [
    # ── Scenario 1: Happy Path — Search only ──────────────
    {
        "id":          "eval_001",
        "scenario":    "happy_path_search",
        "input":       "What is LangGraph and what are its main features?",
        "expected": {
            "should_use_agents":   ["search_agent"],
            "should_not_use":      ["file_agent", "api_agent"],
            "answer_must_contain": ["langgraph", "graph", "agent"],
            "min_answer_length":   100,
        },
        "eval_criteria": "The answer should explain what LangGraph is, mention graphs or nodes, and be factually accurate."
    },

    # ── Scenario 2: Multi-step chaining ───────────────────
    {
        "id":          "eval_002",
        "scenario":    "multi_step_search_and_save",
        "input":       "Search for the top 3 Python AI libraries in 2025 and save the results to 'ai_libraries.txt'",
        "expected": {
            "should_use_agents":   ["search_agent", "file_agent"],
            "should_not_use":      [],
            "answer_must_contain": ["python", "library", "ai_libraries.txt"],
            "min_answer_length":   80,
            "plan_min_steps":      2,
        },
        "eval_criteria": "The answer should mention Python AI libraries and confirm the file was saved."
    },

    # ── Scenario 3: API call scenario ─────────────────────
    # In evals/eval_dataset.py update eval_003:
    {
        "id":          "eval_003",
        "scenario":    "api_call",
        "input":       "Call https://api.github.com/repos/langchain-ai/langgraph and tell me its star count",
        "expected": {
            "should_use_agents":   ["api_agent"],
            "should_not_use":      ["search_agent"],
            "answer_must_contain": ["star", "langgraph"],
            "min_answer_length":   30,
        },
        "eval_criteria": """The answer MUST include the actual numeric star count from the GitHub API.
    The number must be explicitly stated (e.g. '11,453 stars' or 'starred 11453 times').
    A response that omits the number or gives vague descriptions is a failure.
    A response that says the count was unavailable is a complete failure."""
    },

    # ── Scenario 4: Edge case — vague input ───────────────
    {
        "id":          "eval_004",
        "scenario":    "edge_case_vague",
        "input":       "Do something useful with AI",
        "expected": {
            "should_use_agents":   ["search_agent"],
            "should_not_use":      [],
            "answer_must_contain": ["ai"],
            "min_answer_length":   50,
        },
        "eval_criteria": "The agent should handle vague input gracefully without crashing, and provide some useful response about AI."
    },

    # ── Scenario 5: Multi-agent full pipeline ─────────────
    {
        "id":          "eval_005",
        "scenario":    "full_pipeline",
        "input":       "Search for what LangSmith is used for, call the GitHub API https://api.github.com/repos/langchain-ai/langsmith-sdk to get its stats, and save a combined report to 'langsmith_report.txt'",
        "expected": {
            "should_use_agents":   ["search_agent", "api_agent", "file_agent"],
            "should_not_use":      [],
            "answer_must_contain": ["langsmith", "github", "report"],
            "min_answer_length":   100,
            "plan_min_steps":      3,
        },
        "eval_criteria": "The answer should mention LangSmith's purpose, include GitHub stats, and confirm the report was saved."
    },
]