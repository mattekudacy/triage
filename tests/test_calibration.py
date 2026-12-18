"""
Tests for triage.calibration. No model is called: every "answer" is a stub, so
nothing here measures anything.
"""

from __future__ import annotations

from typing import Any

import pytest

from triage import (
    Agent,
    FailurePolicy,
    RecoveryAction,
    TriageEscalationError,
    calibrate_threshold,
)
from triage.classifier.base import ClassificationResult
from triage.classifier.hybrid import HybridClassifier
from triage.classifier.llm import LLMClassifier
from triage.classifier.rules import RulesClassifier
from triage.classifier.systemone import SystemOneClassifier
from triage.feedback import _trajectory_from_correction, load_corrections, record_correction
from triage.taxonomy import FailureContext, FailureType, Step
from triage.trajectory import Trajectory


def make_step(index: int = 0, **kwargs: Any) -> Step:
    kwargs.setdefault("error", "something odd")
    return Step(index=index, action="step", **kwargs)


def record(path: str, expected: FailureType, *steps: Step, task: str = "task") -> None:
    ctx = FailureContext(
        failure_type=FailureType.UNKNOWN,
        trajectory=list(steps),
        critical_step_index=len(steps) - 1,
        original_task=task,
    )
    record_correction(ctx, expected, store_path=path)


class Stub:
    """Answers from a table keyed by the task."""

    def __init__(self, table: dict[str, tuple[FailureType, float]]) -> None:
        self.table = table
        self.calls: list[str] = []

    def classify_with_confidence(self, trajectory: Trajectory, task: str) -> ClassificationResult:
        self.calls.append(task)
        return ClassificationResult(*self.table[task])


class AsyncStub(Stub):
    async def aclassify_with_confidence(
        self, trajectory: Trajectory, task: str
    ) -> ClassificationResult:
        return self.classify_with_confidence(trajectory, task)

    def classify(self, trajectory: Trajectory, task: str) -> FailureType:
        raise AssertionError("unused")


def separable(path: str) -> dict[str, tuple[FailureType, float]]:
    record(path, FailureType.UNKNOWN, make_step(), task="noise")
    record(path, FailureType.TIMEOUT, make_step(), task="slow")
    return {
        "noise": (FailureType.EXTERNAL_FAULT, 0.4),
        "slow": (FailureType.TIMEOUT, 0.9),
    }


# ── replay fidelity ───────────────────────────────────────────────────────────


def rich_steps() -> list[Step]:
    return [
        make_step(
            0,
            tool_called="search",
            tool_input={"q": "a"},
            llm_output="x" * 500,
            exception_type="WeirdError",
            agent_id="planner",
            metadata={"http_status": 418, "private": "not saved"},
        ),
        make_step(1, tool_called="search", tool_input={"q": "b"}),
        make_step(2, tool_called="search", tool_input={"q": "c"}),
    ]


def test_replayed_trajectory_gives_models_the_same_input(tmp_path):
    path = str(tmp_path / "c.jsonl")
    record(path, FailureType.UNKNOWN, *rich_steps())
    original = Trajectory()
    for step in rich_steps():
        original.append(step)
    replayed = _trajectory_from_correction(load_corrections(path)[0])

    llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2")
    assert llm._build_prompt(replayed, "task") == llm._build_prompt(original, "task")
    jev = SystemOneClassifier(base_url="http://localhost:8000")
    assert jev._build_payload(replayed, "task") == jev._build_payload(original, "task")


def test_tool_input_and_extra_metadata_are_not_written(tmp_path):
    path = tmp_path / "c.jsonl"
    record(
        str(path),
        FailureType.UNKNOWN,
        make_step(
            tool_called="login",
            tool_input={"password": "hunter2"},
            metadata={"token": "hunter3"},
        ),
    )
    assert "hunter" not in path.read_text()


def test_different_tool_inputs_do_not_replay_as_a_loop(tmp_path):
    path = str(tmp_path / "c.jsonl")
    record(path, FailureType.UNKNOWN, *rich_steps())
    assert RulesClassifier().fit(path) == {"unknown": {"correct": 1, "wrong": 0}}


def test_identical_tool_inputs_still_replay_as_a_loop(tmp_path):
    path = str(tmp_path / "c.jsonl")
    steps = [make_step(i, tool_called="search", tool_input={"q": "a"}) for i in range(3)]
    record(path, FailureType.LOOP_DETECTED, *steps)
    assert RulesClassifier().fit(path) == {"loop_detected": {"correct": 1, "wrong": 0}}


def test_structured_error_code_survives_replay(tmp_path):
    path = str(tmp_path / "c.jsonl")
    record(path, FailureType.EXTERNAL_FAULT, make_step(metadata={"http_status": 503}))
    assert RulesClassifier().fit(path) == {"external_fault": {"correct": 1, "wrong": 0}}


# ── calibrate_threshold ───────────────────────────────────────────────────────


@pytest.mark.parametrize("stub_class", [Stub, AsyncStub])
async def test_suggests_threshold_between_the_two_groups(tmp_path, stub_class):
    path = str(tmp_path / "c.jsonl")
    stub = stub_class(separable(path))
    report = await calibrate_threshold(stub, path, min_per_group=1)
    assert report.threshold == 0.65
    assert report.reason is None
    assert (report.n_unknown, report.n_answerable) == (1, 1)
    assert len(stub.calls) == 2


async def test_rows_match_what_hybrid_classifier_does(tmp_path):
    path = str(tmp_path / "c.jsonl")
    stub = Stub(separable(path))
    corrections = load_corrections(path)
    report = await calibrate_threshold(stub, corrections, min_per_group=1)
    for row in report.rows:
        hybrid = HybridClassifier(llm=stub, confidence_threshold=row.threshold)
        got = [
            hybrid.classify(_trajectory_from_correction(c), c.task).value == c.expected_type
            for c in corrections
        ]
        assert sum(got) == row.kept + row.recovered


async def test_no_threshold_below_min_per_group(tmp_path):
    path = str(tmp_path / "c.jsonl")
    report = await calibrate_threshold(Stub(separable(path)), path)
    assert report.threshold is None
    assert "too few" in report.reason
    assert report.rows


async def test_no_threshold_when_confidence_does_not_separate(tmp_path):
    path = str(tmp_path / "c.jsonl")
    record(path, FailureType.UNKNOWN, make_step(), task="noise")
    record(path, FailureType.TIMEOUT, make_step(), task="slow")
    stub = Stub(
        {"noise": (FailureType.EXTERNAL_FAULT, 0.9), "slow": (FailureType.TIMEOUT, 0.9)},
    )
    report = await calibrate_threshold(stub, path, min_per_group=1)
    assert report.threshold is None
    assert "refusing every answer" in report.reason


async def test_empty_or_missing_file_suggests_nothing(tmp_path):
    report = await calibrate_threshold(Stub({}), str(tmp_path / "none.jsonl"), min_per_group=0)
    assert report.threshold is None
    assert report.n_corrections == 0


async def test_skipped_corrections_are_counted_and_not_sent_to_the_model(tmp_path):
    path = tmp_path / "c.jsonl"
    record(str(path), FailureType.TIMEOUT, make_step(error="request timed out"), task="rules")
    record(str(path), FailureType.UNKNOWN, make_step(0), task="twice")
    record(str(path), FailureType.UNKNOWN, make_step(7), task="twice")
    with path.open("a") as f:
        f.write(
            '{"task": "old", "expected_type": "unknown", "observed_type": "timeout", '
            '"steps_summary": [{"index": 0, "action": "a", "error": "e"}]}\n'
            '{"task": "gone", "expected_type": "goal_drift", "observed_type": "unknown", '
            '"steps_summary": [{"index": 0, "action": "a", "tool_input_hash": null}]}\n'
        )
    stub = Stub({"twice": (FailureType.UNKNOWN, 0.8)})
    report = await calibrate_threshold(stub, str(path))
    assert stub.calls == ["twice"]
    assert report.n_corrections == 5
    assert report.n_resolved_by_rules == 1
    assert report.n_duplicates == 1
    assert report.n_legacy == 1
    assert report.n_invalid == 1
    assert report.n_unknown == 1


async def test_failed_calls_are_not_scored_as_cautious_answers(tmp_path, monkeypatch):
    path = str(tmp_path / "c.jsonl")
    separable(path)
    llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2", max_retries=0)

    async def boom(prompt: str, system_prompt: str = "") -> str:
        raise ConnectionError("unreachable")

    monkeypatch.setattr(llm, "_call_async", boom)
    report = await calibrate_threshold(llm, path, min_per_group=1)
    assert report.threshold is None
    assert (report.n_no_answer, report.n_unknown, report.n_answerable) == (2, 0, 0)
    assert "backend" in report.reason


async def test_classifier_without_confidence_is_rejected():
    with pytest.raises(TypeError, match="classify_with_confidence"):
        await calibrate_threshold(RulesClassifier(), [])


async def test_report_misclassification_feeds_calibration(tmp_path):
    path = str(tmp_path / "c.jsonl")

    async def failing(task: str, *, record_step: Any, **kwargs: Any) -> str:
        record_step(make_step(tool_called="search", tool_input={"q": task}))
        raise RuntimeError("something odd")

    async def escalate(ctx: FailureContext) -> RecoveryAction:
        return RecoveryAction.ESCALATE("no")

    agent = Agent(failing, FailurePolicy(UNKNOWN=escalate))
    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    agent.report_misclassification(FailureType.TIMEOUT, store_path=path)

    stub = Stub({"task": (FailureType.TIMEOUT, 0.9)})
    report = await calibrate_threshold(stub, path)
    assert (report.n_answerable, report.n_legacy) == (1, 0)


def test_tool_input_json_cannot_encode_is_still_recorded(tmp_path):
    path = str(tmp_path / "c.jsonl")
    record(path, FailureType.UNKNOWN, make_step(tool_called="t", tool_input={"b": b"raw"}))
    assert load_corrections(path)[0].steps_summary[0]["tool_input_hash"]
