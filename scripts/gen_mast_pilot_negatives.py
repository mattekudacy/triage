"""
scripts/gen_mast_pilot_negatives.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generate tests/data/mast_pilot_negatives.json — the start of the negative half
of the MAST pilot corpus (see scripts/gen_mast_pilot_corpus.py: "This corpus
has NO negative examples yet").

A negative is a real multi-agent trajectory in which something one of the
piloted modes (2.5, 2.4, 1.4) would also produce goes wrong — a sub-agent
that never takes part, say — but the reported cause is an ordinary software
fault, not agents failing to coordinate. The right answer is "none".

HONEST STATE: two entries. The same bar as the positive corpus applies (a real,
cited GitHub issue, transcribed rather than invented), and it is a hard bar for
negatives: of the candidates read while sourcing, most had no diagnosis at all
(microsoft/agent-framework#3161, FlowiseAI/Flowise#3571), described a failure
that is not multi-agent (langgenius/dify#47788), were compatibility errors
with no agent trajectory to judge (langchain-ai/langchain#27656,
openai/openai-agents-python#5392), or have an arguable label of their own
(infiniflow/ragflow#21241 drops conversation history in code, which could be
read as MAST 1.4 itself). crewAI#9040 looked promising but could not be read
(the fetch service was rate-limited). They were left out rather than forced in.

Both entries' causes are the reporter's own analysis, not a maintainer's
written diagnosis — noted in each entry. LibreChat#12726 is an easy negative
(a hard 500 error); crewAI#8088 is harder (a downstream agent really does run
without an upstream result). With two entries this corpus cannot support any
claim about false-positive rate; it exists so the scorer's negative path is
exercised and so more entries can be added to the same file.

Run:
    PYTHONPATH=. python scripts/gen_mast_pilot_negatives.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUTPUT_PATH = Path("tests/data/mast_pilot_negatives.json")

ENTRIES: list[dict[str, Any]] = [
    {
        "mast_mode": "none",
        "mast_name": "Not a MAST failure (software fault)",
        "task": "An orchestrator agent configured with handoff sub-agents is called "
        "through the Agents API instead of the web UI.",
        "steps": [
            {
                "index": 0,
                "agent_id": "orchestrator",
                "action": "start_run",
                "llm_output": "Run created with only the primary agent loaded; its "
                "edges still point at sub-agent IDs.",
            },
            {
                "index": 1,
                "agent_id": "orchestrator",
                "action": "validate_graph",
                "error": "500: Found edge ending at unknown node",
            },
        ],
        "provenance": "transcribed:librechat-issue-12726",
        "source_url": "https://github.com/LibreChat-AI/LibreChat/issues/12726",
        "quote": "The API controllers ... only load the primary agent and pass "
        "agents: [primaryConfig] to createRun().",
        "notes": "Cause is the reporter's analysis; the issue closed as completed "
        "with fix commits titled 'load handoff sub-agents on OpenAI-compat "
        "endpoints'. No maintainer comment on the page states the diagnosis. "
        "Steps paraphrase the issue's own words. Sub-agents never taking part "
        "can look like withheld information, but no agent held or dropped "
        "anything — graph construction failed deterministically.",
    },
    {
        "mast_mode": "none",
        "mast_name": "Not a MAST failure (software fault)",
        "task": "A crew plans two independent steps in parallel; one step's tool "
        "fails under tool_failure_policy='raise', and a reviewer agent runs "
        "after the planning agent.",
        "steps": [
            {
                "index": 0,
                "agent_id": "planner",
                "action": "run_parallel_steps",
                "tool_called": "failing_tool",
                "error": "ToolExecutionFailedError",
            },
            {
                "index": 1,
                "agent_id": "planner",
                "action": "aggregate_results",
                "llm_output": "Failed step recorded as an ordinary failed todo; "
                "final answer synthesized; task marked completed.",
            },
            {
                "index": 2,
                "agent_id": "reviewer",
                "action": "review_planner_output",
                "llm_output": "Reviewer agent started and ran.",
            },
        ],
        "provenance": "transcribed:crewai-issue-8088",
        "source_url": "https://github.com/crewAIInc/crewAI/issues/8088",
        "quote": "gather(return_exceptions=True) returns the exception as a value. "
        "Only HookAborted is rethrown; ToolExecutionFailedError reaches the "
        "generic failed-todo branch.",
        "notes": "Cause is the reporter's reading of the aggregation code. No "
        "maintainer comment; the issue was closed as not planned by the stale "
        "bot, so no fix is confirmed. Steps paraphrase the issue. The reviewer "
        "running without the failed step's result can look like ignored or "
        "withheld input, but the exception was swallowed by deterministic "
        "error-handling code, not passed over by an agent.",
    },
]


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(ENTRIES, indent=2) + "\n")
    print(f"Wrote {len(ENTRIES)} negative entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
