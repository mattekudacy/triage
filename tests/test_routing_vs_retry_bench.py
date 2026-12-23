"""Wiring of scripts/routing_vs_retry_bench.py with a scripted model. No model calls."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "routing_vs_retry_bench", _ROOT / "scripts" / "routing_vs_retry_bench.py"
)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench  # dataclasses look the module up by name
_SPEC.loader.exec_module(bench)


def _entry(label: str, error: str = "boom", exc: str = "SomeError") -> dict[str, Any]:
    return {"label": label, "error": error, "exception_type": exc, "metadata": {}}


def test_stale_tool_list_fails_until_refreshed() -> None:
    env = bench.Environment.for_entry(_entry("wrong_tool_called", "tool 'x' not found"))
    name = env.manifest()[0]["function"]["name"]
    assert name == bench.STALE_TOOL
    with pytest.raises(bench.InjectedError, match="tool 'x' not found"):
        env.call(name, {bench.ARG: "A-100"})
    env.refresh()
    assert env.manifest()[0]["function"]["name"] == bench.TOOL
    assert env.call(bench.TOOL, {bench.ARG: "A-100"}) == bench.PRICES["A-100"]


def test_stale_schema_fails_until_refreshed() -> None:
    env = bench.Environment.for_entry(_entry("schema_mismatch"))
    params = env.manifest()[0]["function"]["parameters"]["properties"]
    assert list(params) == [bench.STALE_ARG]
    with pytest.raises(bench.InjectedError):
        env.call(bench.TOOL, {bench.STALE_ARG: "A-100"})
    env.refresh()
    assert list(env.manifest()[0]["function"]["parameters"]["properties"]) == [bench.ARG]


def test_transient_fault_heals_after_one_failure_and_keeps_corpus_type_name() -> None:
    env = bench.Environment.for_entry(
        _entry("external_fault", "503 Service Unavailable", "HfHubHTTPError")
    )
    with pytest.raises(bench.InjectedError) as info:
        env.call(bench.TOOL, {bench.ARG: "B-204"})
    assert type(info.value).__name__ == "HfHubHTTPError"
    assert env.call(bench.TOOL, {bench.ARG: "B-204"}) == bench.PRICES["B-204"]


def test_unknown_labels_are_skipped_and_counted() -> None:
    entries, skipped = bench.load_entries(["d", "e", "f"])
    assert skipped == {"unknown": 5}
    assert {e["label"] for _, _, e in entries} == set(bench.SELF_HEALING + bench.ROUTING_SENSITIVE)


async def test_stub_arms_behave_as_designed() -> None:
    trials, _ = await bench.run_bench(
        bench.StubChat(),
        corpora=["d"],
        runs=1,
        max_retries=2,
        max_turns=4,
        classifier_name="oracle",
    )
    s = bench.summarize(trials)
    sh, rs = s["no_recovery"]["self_healing"], s["no_recovery"]["routing_sensitive"]
    assert sh["success"] == 0 and rs["success"] == 0
    for arm in ("error_feedback", "blind_retry"):
        assert s[arm]["self_healing"]["success"] == s[arm]["self_healing"]["n"]
        assert s[arm]["routing_sensitive"]["success"] == 0
    for arm in ("refresh_always", "triage"):
        assert s[arm]["routing_sensitive"]["success"] == s[arm]["routing_sensitive"]["n"]
    # an oracle never refreshes on a self-healing failure; refresh_always always does
    sh_triage = [t for t in trials if t.arm == "triage" and t.label in bench.SELF_HEALING]
    assert all(t.refreshes == 0 for t in sh_triage)
    assert (
        s["triage_first_classification_correct"]["hits"]
        == s["triage_first_classification_correct"]["n"]
    )


async def test_rules_classifier_drives_triage_arm() -> None:
    trials, _ = await bench.run_bench(
        bench.StubChat(),
        corpora=["e"],
        runs=1,
        max_retries=2,
        max_turns=4,
        classifier_name="rules",
        arms=("triage",),
    )
    # JSON-RPC -32601 entry in corpus E is classified by its code and recovered
    mcp = [t for t in trials if t.index == 0]
    assert mcp[0].classified_as[0] == "wrong_tool_called"
    assert mcp[0].success


class _BrokenModel:
    def chat(self, messages: Any, tools: Any) -> Any:
        raise bench.HarnessError("429 from the bench's own model")


@pytest.mark.parametrize("arm", bench.ARMS)
async def test_model_failure_is_excluded_not_scored(arm: str) -> None:
    trials, _ = await bench.run_bench(
        _BrokenModel(),
        corpora=["d"],
        runs=1,
        max_retries=2,
        max_turns=4,
        classifier_name="rules",
        limit=2,
        arms=(arm,),
    )
    assert all(t.harness_error and not t.success for t in trials)
    s = bench.summarize(trials)
    assert s[arm]["self_healing"]["n"] + s[arm]["routing_sensitive"]["n"] == 0
    assert s[arm]["harness_errors"] == len(trials)


async def test_dead_endpoint_aborts_early_and_names_the_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="all failed with harness errors"):
        await bench.run_bench(
            _BrokenModel(),
            corpora=["d"],
            runs=1,
            max_retries=2,
            max_turns=4,
            classifier_name="rules",
            limit=10,
            arms=("blind_retry",),
        )
    err = capsys.readouterr().err
    assert err.count("harness error (") == 1  # the same message is printed once
    assert "429 from the bench's own model" in err


def test_report_marks_stub_runs() -> None:
    meta = {
        "model": "stub",
        "corpora": ["d"],
        "runs": 1,
        "classifier": "rules",
        "max_retries": 2,
        "skipped": {},
        "stub": True,
    }
    assert "not a measurement" in bench.format_report(bench.summarize([]), meta)


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("12.50", True), ("$12.5", True), ("The price is 12.50 USD", True), ("7.25", False)],
)
def test_answer_check(answer: str, ok: bool) -> None:
    assert bench._correct(answer, "A-100") is ok
