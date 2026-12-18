"""Opt-in OTel span auto-capture inside Agent.run() (design: docs/plans/2026-12-18-*)."""

from __future__ import annotations

import asyncio
import logging
import threading

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402

import triage  # noqa: E402
from triage.observability.otel_capture import SpanCollector  # noqa: E402
from triage.observability.otel_ingest import trajectory_from_spans  # noqa: E402


async def _retry(ctx):
    return triage.RecoveryAction.RETRY()


def _policy() -> triage.FailurePolicy:
    return triage.FailurePolicy(
        EXTERNAL_FAULT=_retry, default=triage.FailurePolicy.escalate_by_default()
    )


def _tracer(collector: SpanCollector | None = None):
    provider = TracerProvider()
    if collector is not None:
        provider.add_span_processor(collector)
    return provider.get_tracer("test")


def _tool(tracer, name: str, *, status: int | None = None, fail: str | None = None):
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("gen_ai.tool.name", name)
        if status is not None:
            span.set_attribute("http.response.status_code", status)
        if fail:
            raise RuntimeError(fail)


async def test_no_collector_behaviour_unchanged():
    tracer = _tracer()
    seen: list = []

    async def fn(task, *, record_step, **kw):
        _tool(tracer, "t")
        return "ok"

    agent = triage.Agent(fn, policy=_policy(), on_step=seen.append)
    assert await agent.run("x") == "ok"
    assert seen == []


async def test_failure_classified_from_captured_spans_and_retry_is_clean():
    collector = SpanCollector()
    tracer = _tracer(collector)
    calls = {"n": 0}
    steps_seen: list = []

    async def fn(task, *, record_step, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            _tool(tracer, "search", status=503, fail="boom")
        _tool(tracer, "search-ok")
        return "done"

    agent = triage.Agent(fn, policy=_policy(), on_step=steps_seen.append, tracer=tracer)
    assert await agent.run("x") == "done"
    assert calls["n"] == 2
    names = [s.tool_called for s in steps_seen]
    # attempt 1 produced one step, attempt 2 one step; no replay of attempt 1 in attempt 2
    assert names == ["search", "search-ok"]
    assert [s.index for s in steps_seen] == [0, 0]


async def test_concurrent_runs_isolated_even_inside_shared_user_span():
    collector = SpanCollector()
    tracer = _tracer(collector)
    seen: dict[str, list[str]] = {}

    async def fn(task, *, record_step, **kw):
        await asyncio.sleep(0)
        _tool(tracer, f"tool-{task}")
        await asyncio.sleep(0)
        return task

    def make(task_id):
        bucket: list[str] = []
        seen[task_id] = bucket
        return triage.Agent(fn, policy=_policy(), on_step=lambda s: bucket.append(s.tool_called))

    a, b = make("a"), make("b")
    with tracer.start_as_current_span("user-outer"):
        await asyncio.gather(a.run("a"), b.run("b"))
    assert seen == {"a": ["tool-a"], "b": ["tool-b"]}


async def test_same_agent_concurrent_runs_isolated():
    collector = SpanCollector()
    tracer = _tracer(collector)
    got: list[str] = []

    async def fn(task, *, record_step, **kw):
        await asyncio.sleep(0)
        _tool(tracer, f"tool-{task}")
        await asyncio.sleep(0)
        return task

    agent = triage.Agent(fn, policy=_policy(), on_step=lambda s: got.append(s.tool_called))
    await asyncio.gather(agent.run("a"), agent.run("b"))
    assert sorted(got) == ["tool-a", "tool-b"]


async def test_sync_callable_in_worker_thread():
    collector = SpanCollector()
    tracer = _tracer(collector)
    got: list[str] = []
    threads: set[int] = set()

    def fn(task, *, record_step, **kw):
        threads.add(threading.get_ident())
        _tool(tracer, "sync-tool")
        return "ok"

    agent = triage.Agent(fn, policy=_policy(), on_step=lambda s: got.append(s.tool_called))
    await agent.run("x")
    assert got == ["sync-tool"]
    assert threading.get_ident() not in threads


async def test_manual_steps_win_no_duplicates():
    collector = SpanCollector()
    tracer = _tracer(collector)
    got: list[str] = []

    async def fn(task, *, record_step, **kw):
        _tool(tracer, "captured")
        record_step(triage.Step(index=0, action="manual", tool_called="manual"))
        return "ok"

    agent = triage.Agent(fn, policy=_policy(), on_step=lambda s: got.append(s.tool_called))
    await agent.run("x")
    assert got == ["manual"]


async def test_collector_error_does_not_break_run():
    class Raising(SpanCollector):
        def on_end(self, span):
            raise RuntimeError("processor bug")

    tracer = _tracer(Raising())

    async def fn(task, *, record_step, **kw):
        _tool(tracer, "t")
        return "ok"

    assert await triage.Agent(fn, policy=_policy()).run("x") == "ok"


async def test_max_spans_cap_warns_and_run_continues(caplog):
    collector = SpanCollector(max_spans=2)
    tracer = _tracer(collector)
    got: list[str] = []

    async def fn(task, *, record_step, **kw):
        for i in range(5):
            _tool(tracer, f"t{i}")
        return "ok"

    agent = triage.Agent(fn, policy=_policy(), on_step=lambda s: got.append(s.tool_called))
    with caplog.at_level(logging.WARNING, logger="triage"):
        assert await agent.run("x") == "ok"
    assert got == ["t0", "t1"]
    assert sum("cap reached" in r.message for r in caplog.records) == 1


def test_renumber_contiguous_indices():
    collector = SpanCollector()
    tracer = _tracer(collector)
    from triage.observability.otel_capture import _capture_sink_var, _CaptureSink

    sink = _CaptureSink()
    token = _capture_sink_var.set(sink)
    try:
        _tool(tracer, "a")
        with tracer.start_as_current_span("infra"):
            pass
        _tool(tracer, "b")
    finally:
        _capture_sink_var.reset(token)
    assert [s.index for s in trajectory_from_spans(sink.spans, include_all=True).steps] == [0, 1, 2]
    assert [s.index for s in trajectory_from_spans(sink.spans, renumber=True).steps] == [0, 1]


async def test_sentinel_step_when_raises_before_any_span():
    _tracer(SpanCollector())
    contexts: list = []

    async def fn(task, *, record_step, **kw):
        raise RuntimeError("503 service unavailable")

    agent = triage.Agent(fn, policy=_policy(), max_recovery_attempts=0, on_failure=contexts.append)
    with pytest.raises(triage.TriageEscalationError):
        await agent.run("x")
    assert contexts[0].trajectory[0].action == "<no steps recorded>"


async def test_sink_does_not_leak_after_escalation():
    from triage.observability.otel_capture import _capture_sink_var

    async def fn(task, *, record_step, **kw):
        raise RuntimeError("weird")

    agent = triage.Agent(fn, policy=_policy())
    with pytest.raises(triage.TriageEscalationError):
        await agent.run("x")
    assert _capture_sink_var.get() is None


async def test_captured_steps_are_risk_scored_at_harvest():
    from triage.scorer.base import RiskScore

    tracer = _tracer(SpanCollector())
    ran: list[str] = []

    async def fn(task, *, record_step, **kw):
        _tool(tracer, "drop_table")
        ran.append("drop_table")  # the tool has already run by harvest time
        return "ok"

    agent = triage.Agent(
        fn,
        policy=_policy(),
        risk_scorer=lambda step, trajectory: RiskScore(score=1.0, reason="destructive"),
        risk_threshold=0.5,
    )
    with pytest.raises(triage.TriageAbortError):
        await agent.run("x")
    assert ran == ["drop_table"]
