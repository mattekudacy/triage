"""
triage.adapters.openai_agents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Wraps an OpenAI Agents SDK ``Agent`` with triage failure recovery.

The SDK is still pre-1.0, so this adapter deliberately touches only two parts of
its public surface: ``Runner.run()`` and the ``RunHooks`` callbacks.

Install: pip install triage-agent[openai-agents]
"""

from __future__ import annotations

import json
from typing import Any

try:
    from agents import RunHooks, Runner
except ImportError as exc:
    raise ImportError(
        "OpenAI Agents SDK adapter requires 'openai-agents'. "
        "Install it with: pip install triage-agent[openai-agents]"
    ) from exc

from triage.agent import Agent, TriageAbortError, TriageEscalationError, TriageSuspendedError
from triage.policy import FailurePolicy
from triage.taxonomy import Step
from triage.usage import Usage

_TRIAGE_ERRORS = (TriageAbortError, TriageEscalationError, TriageSuspendedError)


class _TriageHooks(RunHooks):  # type: ignore[misc]
    """Translate SDK lifecycle callbacks into Steps, forwarding to the caller's hooks.

    A tool call is recorded as a single Step, when it starts, and its output is
    filled in when it ends. One Step per call keeps ``LOOP_DETECTED`` working
    (it compares consecutive steps), and recording before the tool executes lets
    a ``risk_scorer`` stop it.
    """

    def __init__(self, record_step: Any, record_usage: Any, user_hooks: Any) -> None:
        self._record_step = record_step
        self._record_usage = record_usage
        self._user = user_hooks
        self._index = 0
        self._pending: dict[str, Step] = {}
        self._last: Step | None = None
        # Model text that came with tool calls; goes on the first of those tool steps.
        self._text: str | None = None
        self._text_agent: str | None = None

    def _record(self, action: str, **fields: Any) -> Step:
        step = Step(index=self._index, action=action, **fields)
        self._index += 1
        self._last = step
        self._record_step(step)
        return step

    def _flush_text(self) -> None:
        if self._text is not None:
            text, self._text = self._text, None
            self._record("llm_turn", llm_output=text, agent_id=self._text_agent)

    async def on_llm_start(self, context: Any, agent: Any, *args: Any) -> None:
        self._flush_text()
        if self._user is not None:
            await self._user.on_llm_start(context, agent, *args)

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        usage = response.usage
        self._record_usage(
            Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        )
        parts: list[str] = []
        calls_tool = False
        for item in response.output:
            kind = getattr(item, "type", None)
            if kind == "message":
                parts.extend(getattr(c, "text", "") or "" for c in item.content)
            elif kind == "function_call":
                calls_tool = True
        text = "".join(parts)
        if text:
            self._text, self._text_agent = text, agent.name
            if not calls_tool:
                self._flush_text()
        if self._user is not None:
            await self._user.on_llm_end(context, agent, response)

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        raw = getattr(context, "tool_arguments", None)
        tool_input: dict[str, Any] | None = None
        if raw is not None:
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = raw
            tool_input = parsed if isinstance(parsed, dict) else {"input": parsed}
        key = getattr(context, "tool_call_id", None) or tool.name
        text, self._text = self._text, None
        self._pending[key] = self._record(
            f"tool:{tool.name}",
            # Without arguments, every call to the tool would look identical and
            # read as a loop, so leave tool_called unset.
            tool_called=tool.name if tool_input is not None else None,
            tool_input=tool_input,
            llm_output=text,
            agent_id=agent.name,
        )
        if self._user is not None:
            await self._user.on_tool_start(context, agent, tool)

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        key = getattr(context, "tool_call_id", None) or tool.name
        step = self._pending.pop(key, None)
        if step is not None:
            step.tool_output = result
        if self._user is not None:
            await self._user.on_tool_end(context, agent, tool, result)

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        if self._user is not None:
            await self._user.on_agent_start(context, agent)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        if self._user is not None:
            await self._user.on_agent_end(context, agent, output)

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        if self._user is not None:
            await self._user.on_handoff(context, from_agent, to_agent)

    def record_failure(self, exc: Exception) -> None:
        """Put the exception on a Step so the classifier can see it."""
        self._flush_text()
        # The SDK wraps a raising tool in UserError; the cause carries the real type.
        root = exc.__cause__ or exc
        status = getattr(root, "status_code", None)
        metadata = {"http_status": status} if isinstance(status, int) else {}
        message = str(exc) or type(exc).__name__

        # A tool that raised is still pending, so its step is the one that failed.
        # Otherwise use the last step, as Agent does: appending a new one would
        # push tool calls out of the window LOOP_DETECTED looks at.
        step = self._last
        if self._pending:
            pending = list(self._pending.values())
            step = next(
                (s for s in pending if f"tool {s.tool_called}:" in message),
                pending[-1],
            )

        if step is None:
            self._record(
                "runner_error",
                error=message,
                exception_type=type(root).__name__,
                metadata=metadata,
            )
        else:
            step.error = message
            step.exception_type = type(root).__name__
            step.metadata.update(metadata)


def _find_triage_error(exc: BaseException) -> BaseException | None:
    """Return the triage control-flow error the SDK wrapped, if there is one."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, _TRIAGE_ERRORS):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def wrap_openai_agents(
    sdk_agent: Any,
    policy: FailurePolicy,
    **kwargs: Any,
) -> Agent:
    """Wrap an OpenAI Agents SDK ``Agent`` with triage recovery.

    Each attempt is one ``Runner.run()`` call, so a retry starts the SDK run from
    the beginning and tools may execute again. Keyword arguments to
    ``Agent.run()`` (``context``, ``max_turns``, ``run_config``, ``hooks``,
    ``session``, ...) are passed to ``Runner.run()``. A recovery hint or subgoal
    is appended to the task text so the model sees it.

    Returns ``result.final_output``. If the run stopped to wait for tool
    approval, the SDK ``RunResult`` is returned instead, so that
    ``result.interruptions`` is not silently lost.
    """

    async def wrapped_fn(task: str, *, record_step: Any, record_usage: Any, **kw: Any) -> Any:
        hint = kw.get("_triage_hint")
        subgoal = kw.get("_triage_subgoal")
        run_kwargs = {
            k: v
            for k, v in kw.items()
            if k not in ("update_state", "record_compensator") and not k.startswith("_triage_")
        }
        hooks = _TriageHooks(record_step, record_usage, run_kwargs.pop("hooks", None))

        prompt = task
        if hint:
            prompt += f"\n\nRecovery guidance: {hint}"
        if subgoal:
            prompt += f"\n\nResume from this subgoal: {subgoal}"

        try:
            result = await Runner.run(sdk_agent, prompt, hooks=hooks, **run_kwargs)
        except Exception as exc:
            triage_error = _find_triage_error(exc)
            if triage_error is not None:
                raise triage_error from None
            hooks.record_failure(exc)
            raise

        hooks._flush_text()
        if result.interruptions:
            return result
        return result.final_output

    return Agent(wrapped_fn, policy, **kwargs)
