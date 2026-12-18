"""The using-triage skill's example must run, and its frontmatter must be valid."""

from __future__ import annotations

import re
from pathlib import Path

SKILL = Path(__file__).parent.parent / "claude-plugin" / "skills" / "using-triage" / "SKILL.md"


def _text() -> str:
    return SKILL.read_text()


def test_frontmatter_has_name_and_description() -> None:
    m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", _text())
    assert m, "SKILL.md must start with name and description frontmatter"
    assert m.group(1) == "using-triage"
    assert len(m.group(2)) > 50


def test_minimal_example_runs_and_recovers(capsys) -> None:  # type: ignore[no-untyped-def]
    blocks = re.findall(r"```python\n(.*?)```", _text(), re.S)
    example = blocks[0]
    exec(compile(example, "SKILL.md", "exec"), {"__name__": "skill_example"})
    assert capsys.readouterr().out.strip() == "ok"


def test_every_named_api_exists() -> None:
    import importlib

    import triage
    from triage import testing
    from triage.mcp_errors import mcp_error_metadata  # noqa: F401

    replan = importlib.import_module("triage.strategies.replan")
    retry = importlib.import_module("triage.strategies.retry")
    saga = importlib.import_module("triage.strategies.saga")

    for name in (
        "Agent",
        "FailurePolicy",
        "FailureType",
        "TriageEscalationError",
        "TriageAbortError",
        "get_recorder",
        "get_state_updater",
        "calibrate_threshold",
    ):
        assert hasattr(triage, name), name
    for name in ("make_step", "RecordingAgent", "assert_classifies_as"):
        assert hasattr(testing, name), name
    assert hasattr(retry, "backoff_and_retry") and hasattr(retry, "retry_with_tool_manifest")
    assert hasattr(replan, "replan") and hasattr(replan, "resume_from_subgoal")
    assert hasattr(saga, "compensating_rollback")
    assert hasattr(triage.Agent, "report_misclassification")
