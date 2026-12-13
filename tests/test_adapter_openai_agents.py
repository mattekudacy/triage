"""Tests for the OpenAI Agents SDK adapter.

These drive the real SDK ``Runner`` with a scripted ``Model``, so no API key or
network is needed. The model is written here rather than taken from
``agents.testing`` so the tests also run against older SDK releases.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("agents")

from agents import Agent as SDKAgent  # noqa: E402
from agents import RunHooks, SQLiteSession, function_tool, set_tracing_disabled  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.usage import Usage as SDKUsage  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from pydantic import BaseModel  # noqa: E402

from triage.adapters.openai_agents import wrap_openai_agents  # noqa: E402
from triage.agent import TriageAbortError, TriageEscalationError  # noqa: E402
from triage.policy import FailurePolicy, RecoveryAction  # noqa: E402
from triage.scorer.base import RiskScore  # noqa: E402
from triage.taxonomy import FailureContext, FailureType  # noqa: E402

set_tracing_disabled(True)


class ScriptedModel(Model):
    """Returns one scripted turn per call; an exception in the script is raised."""

    def __init__(self, *turns: Any) -> None:
        self.turns = list(turns)
        self.inputs: list[str] = []

    async def get_response(self, system_instructions: Any, input: Any, *a: Any, **kw: Any) -> Any:
        self.inputs.append(str(input))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        usage = SDKUsage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15)
        return ModelResponse(output=turn, usage=usage, response_id=None)

    async def stream_response(self, *a: Any, **kw: Any) -> Any:
        raise NotImplementedError
        yield


def text(value: str) -> list[Any]:
    part = ResponseOutputText(text=value, type="output_text", annotations=[])
    return [
        ResponseOutputMessage(
            id="m", type="message", role="assistant", status="completed", content=[part]
        )
    ]


def call(name: str, arguments: str = '{"q": "x"}', call_id: str = "c1") -> list[Any]:
    return [
        ResponseFunctionToolCall(
            type="function_call", name=name, arguments=arguments, call_id=call_id
        )
    ]


executed: list[str] = []


@function_tool
def lookup(q: str) -> str:
    """Look something up."""
    executed.append(q)
    return f"result for {q}"


@function_tool(failure_error_function=None)
def flaky(q: str) -> str:
    """Always fails."""
    raise RuntimeError("503 Service Unavailable")


@function_tool(needs_approval=True)
def guarded(q: str) -> str:
    """Needs approval."""
    return q


@pytest.fixture(autouse=True)
def _clear_executed() -> None:
    executed.clear()


def sdk_agent(model: Model, **kwargs: Any) -> Any:
    kwargs.setdefault("tools", [lookup, flaky, guarded])
    return SDKAgent(name="helper", model=model, **kwargs)


class Capture:
    """A policy that records each FailureContext, then applies ``action``."""

    def __init__(self, action: RecoveryAction | None = None) -> None:
        self.contexts: list[FailureContext] = []
        self.action = action or RecoveryAction.ESCALATE("stop")
        self.policy = FailurePolicy(default=self._strategy)

    async def _strategy(self, ctx: FailureContext) -> RecoveryAction:
        self.contexts.append(ctx)
        return self.action


async def test_success_returns_final_output_and_records_tool_call() -> None:
    model = ScriptedModel(call("lookup"), text("done"))
    steps: list[Any] = []
    agent = wrap_openai_agents(sdk_agent(model), Capture().policy, on_step=steps.append)

    assert await agent.run("task") == "done"
    assert [s.action for s in steps] == ["tool:lookup", "llm_turn"]
    assert steps[0].tool_input == {"q": "x"}
    assert steps[0].tool_output == "result for x"
    assert steps[0].agent_id == "helper"
    assert steps[1].llm_output == "done"


async def test_text_sent_with_a_tool_call_stays_on_the_tool_step() -> None:
    model = ScriptedModel(text("looking it up") + call("lookup"), text("done"))
    steps: list[Any] = []
    agent = wrap_openai_agents(sdk_agent(model), Capture().policy, on_step=steps.append)

    await agent.run("task")
    assert [s.action for s in steps] == ["tool:lookup", "llm_turn"]
    assert steps[0].llm_output == "looking it up"


async def test_raising_tool_classifies_as_external_fault_and_retries() -> None:
    model = ScriptedModel(call("flaky"), text("recovered"))
    capture = Capture(RecoveryAction.RETRY(hint="try again"))
    agent = wrap_openai_agents(sdk_agent(model), capture.policy)

    assert await agent.run("task") == "recovered"
    (ctx,) = capture.contexts
    assert ctx.failure_type == FailureType.EXTERNAL_FAULT
    (step,) = ctx.trajectory
    assert step.tool_called == "flaky"
    assert step.exception_type == "RuntimeError"
    assert "try again" in model.inputs[1]
    assert "try again" not in model.inputs[0]


async def test_resume_subgoal_reaches_the_model() -> None:
    model = ScriptedModel(TimeoutError("request timed out"), text("ok"))
    agent = wrap_openai_agents(
        sdk_agent(model), Capture(RecoveryAction.RESUME("write the summary")).policy
    )

    assert await agent.run("task") == "ok"
    assert "write the summary" in model.inputs[1]


async def test_model_error_after_a_tool_call_is_attached_to_that_step() -> None:
    class RateLimited(Exception):
        status_code = 429

    model = ScriptedModel(call("lookup"), RateLimited("slow down"))
    capture = Capture()
    agent = wrap_openai_agents(sdk_agent(model), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    (ctx,) = capture.contexts
    assert ctx.failure_type == FailureType.EXTERNAL_FAULT
    (step,) = ctx.trajectory
    assert step.tool_output == "result for x"
    assert step.exception_type == "RateLimited"
    assert step.metadata == {"http_status": 429}


async def test_model_error_before_any_step_records_one() -> None:
    capture = Capture()
    model = ScriptedModel(TimeoutError("request timed out"))
    agent = wrap_openai_agents(sdk_agent(model), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    (step,) = capture.contexts[0].trajectory
    assert (step.action, step.exception_type) == ("runner_error", "TimeoutError")
    assert capture.contexts[0].failure_type == FailureType.TIMEOUT


async def test_repeated_tool_call_is_detected_as_loop_at_max_turns() -> None:
    turns = [text("again") + call("lookup", call_id=f"c{i}") for i in range(3)]
    capture = Capture()
    agent = wrap_openai_agents(sdk_agent(ScriptedModel(*turns)), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task", max_turns=3)
    (ctx,) = capture.contexts
    assert ctx.failure_type == FailureType.LOOP_DETECTED
    assert len(ctx.trajectory) == 3
    assert "Max turns" in (ctx.trajectory[-1].error or "")


async def test_risk_scorer_abort_stops_the_tool_and_is_not_retried() -> None:
    capture = Capture(RecoveryAction.RETRY())
    agent = wrap_openai_agents(
        sdk_agent(ScriptedModel(call("lookup"), text("unreachable"))),
        capture.policy,
        risk_scorer=lambda step, trajectory: RiskScore(score=1.0, reason="destructive"),
    )

    with pytest.raises(TriageAbortError, match="destructive"):
        await agent.run("task")
    assert executed == []
    assert capture.contexts == []


async def test_usage_counts_against_the_token_budget() -> None:
    model = ScriptedModel(call("lookup"), RuntimeError("503"), text("unreachable"))
    agent = wrap_openai_agents(
        sdk_agent(model), Capture(RecoveryAction.RETRY()).policy, max_tokens=1
    )

    with pytest.raises(TriageEscalationError, match="token"):
        await agent.run("task")


async def test_caller_hooks_still_fire() -> None:
    seen: list[str] = []

    class Mine(RunHooks):  # type: ignore[misc]
        async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
            seen.append(f"start:{tool.name}")

        async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
            seen.append(f"end:{tool.name}")

        async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
            seen.append(f"agent_end:{output}")

    agent = wrap_openai_agents(
        sdk_agent(ScriptedModel(call("lookup"), text("done"))), Capture().policy
    )

    await agent.run("task", hooks=Mine())
    assert seen == ["start:lookup", "end:lookup", "agent_end:done"]


async def test_pending_approval_returns_the_run_result() -> None:
    agent = wrap_openai_agents(sdk_agent(ScriptedModel(call("guarded"))), Capture().policy)

    result = await agent.run("task")
    assert len(result.interruptions) == 1


async def test_update_state_is_not_forwarded_to_the_runner() -> None:
    agent = wrap_openai_agents(sdk_agent(ScriptedModel(text("ok"))), Capture().policy)

    assert await agent.run("task", context={"user": 1}) == "ok"


async def test_unknown_tool_reaches_the_classifier() -> None:
    capture = Capture()
    agent = wrap_openai_agents(sdk_agent(ScriptedModel(call("missing"))), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    (ctx,) = capture.contexts
    assert "missing" in (ctx.trajectory[-1].error or "")
    assert ctx.failure_type == FailureType.WRONG_TOOL_CALLED


async def test_invalid_structured_output_classifies_as_schema_mismatch() -> None:
    class Answer(BaseModel):
        value: int

    capture = Capture()
    model = ScriptedModel(text("not json"))
    agent = wrap_openai_agents(sdk_agent(model, output_type=Answer), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    assert capture.contexts[0].failure_type == FailureType.SCHEMA_MISMATCH


async def test_parallel_tool_calls_put_the_error_on_the_failing_tool() -> None:
    both = call("flaky", call_id="c1") + call("lookup", call_id="c2")
    capture = Capture()
    agent = wrap_openai_agents(sdk_agent(ScriptedModel(both)), capture.policy)

    with pytest.raises(TriageEscalationError):
        await agent.run("task")
    steps = {s.tool_called: s for s in capture.contexts[0].trajectory}
    assert "503" in (steps["flaky"].error or "")
    assert steps["flaky"].exception_type == "RuntimeError"


async def test_steps_after_a_handoff_carry_the_new_agent_id() -> None:
    model = ScriptedModel(call("transfer_to_second", "{}"), text("done"))
    second = SDKAgent(name="second", model=model)
    first = SDKAgent(name="first", model=model, handoffs=[second])
    steps: list[Any] = []
    agent = wrap_openai_agents(first, Capture().policy, on_step=steps.append)

    assert await agent.run("task") == "done"
    assert [(s.action, s.agent_id) for s in steps] == [("llm_turn", "second")]


async def test_recovery_hint_works_with_a_session() -> None:
    model = ScriptedModel(TimeoutError("request timed out"), text("ok"))
    agent = wrap_openai_agents(sdk_agent(model), Capture(RecoveryAction.RETRY(hint="again")).policy)

    assert await agent.run("task", session=SQLiteSession("s1")) == "ok"
    assert "again" in model.inputs[1]
