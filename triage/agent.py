"""
triage.agent
~~~~~~~~~~~~
Agent wrapper. Runs the async agent loop, records steps, classifies
failures, dispatches recovery actions, and executes them.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio

if TYPE_CHECKING:
    from triage.breaker import CircuitBreaker
    from triage.scorer.base import StepRiskScorer

from triage.checkpoint import Checkpoint, CheckpointStore, InMemoryCheckpointStore, make_checkpoint
from triage.classifier.base import Classifier
from triage.classifier.rules import RulesClassifier
from triage.observability.metrics import record_failure as metrics_record_failure
from triage.observability.metrics import record_recovery as metrics_record_recovery
from triage.observability.metrics import record_recovery_end as metrics_record_recovery_end
from triage.observability.metrics import record_run_end as metrics_record_run_end
from triage.observability.metrics import resolve_meter
from triage.observability.otel import (
    classify_span,
    dispatch_span,
    resolve_tracer,
    run_span,
    set_span_classify_result,
    set_span_dispatch_result,
    set_span_run_outcome,
)
from triage.observability.otel_capture import _capture_sink_var, _CaptureSink
from triage.policy import FailurePolicy, RecoveryAction
from triage.streaming import StreamRetryEvent
from triage.suspension import InMemorySuspensionStore, SuspendedRun, SuspensionStore, make_token
from triage.taxonomy import FailureContext, FailureType, Step, TriageContext
from triage.trajectory import Trajectory
from triage.usage import Usage, UsageMeter


def _safe_hook(fn: Callable[..., None], *args: Any) -> None:
    """Call a lifecycle hook, swallowing exceptions so hooks never break a run."""
    try:
        fn(*args)
    except Exception as exc:
        logger.warning(
            "[triage] hook error",
            extra={"triage_event": "hook_error", "error": str(exc)},
        )


logger = logging.getLogger("triage")


def _reset_capture_sink(token: contextvars.Token[_CaptureSink | None]) -> None:
    try:
        _capture_sink_var.reset(token)
    except (ValueError, RuntimeError):
        pass  # already reset, or reset from a different Context


# ── contextvars for zero-signature-change injection ───────────────────────────

_record_step_var: contextvars.ContextVar[Callable[[Step], None] | None] = contextvars.ContextVar(
    "triage_record_step", default=None
)

_update_state_var: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = (
    contextvars.ContextVar("triage_update_state", default=None)
)

_record_usage_var: contextvars.ContextVar[Callable[[Usage], None] | None] = contextvars.ContextVar(
    "triage_record_usage", default=None
)

_record_compensator_var: contextvars.ContextVar[Callable[[int, Callable[[], Any]], None] | None] = (
    contextvars.ContextVar("triage_record_compensator", default=None)
)


def get_recorder() -> Callable[[Step], None]:
    """Return the ``record_step`` callback for the current triage run.

    For use by agents that cannot or do not want to accept ``record_step``
    as a keyword argument::

        from triage.agent import get_recorder
        from triage.taxonomy import Step

        async def my_agent(task: str, **kwargs) -> str:
            record = get_recorder()
            record(Step(index=0, action="fetch", tool_output=data))
            return result

    Raises ``RuntimeError`` if called outside a triage ``Agent.run()`` context.
    """
    fn = _record_step_var.get()
    if fn is None:
        raise RuntimeError(
            "get_recorder() called outside a triage Agent.run() context. "
            "Either call it from within a wrapped agent, or accept record_step "
            "as a keyword argument instead."
        )
    return fn


def get_state_updater() -> Callable[[dict[str, Any]], None]:
    """Return the ``update_state`` callback for the current triage run.

    Raises ``RuntimeError`` if called outside a triage ``Agent.run()`` context.
    """
    fn = _update_state_var.get()
    if fn is None:
        raise RuntimeError("get_state_updater() called outside a triage Agent.run() context.")
    return fn


def get_compensator_recorder() -> Callable[[int, Callable[[], Any]], None]:
    """Return the ``record_compensator`` callback for the current triage run.

    Use this inside a wrapped agent to register a compensating function for
    a step without changing the function signature::

        from triage.agent import get_compensator_recorder

        async def my_agent(task: str, *, record_step, **kwargs) -> str:
            charge_id = await charge_card(amount)
            record_step(Step(index=1, action="charge_card"))
            get_compensator_recorder()(1, lambda: refund_card(charge_id))

    Raises ``RuntimeError`` if called outside a triage ``Agent.run()`` context.
    """
    fn = _record_compensator_var.get()
    if fn is None:
        raise RuntimeError(
            "get_compensator_recorder() called outside a triage Agent.run() context."
        )
    return fn


def get_usage_recorder() -> Callable[[Usage], None]:
    """Return the ``record_usage`` callback for the current triage run.

    Call this inside a wrapped agent to report token and cost usage::

        from triage.agent import get_usage_recorder
        from triage.usage import Usage

        async def my_agent(task: str, *, record_step, **kwargs) -> str:
            result = await call_llm(prompt)
            get_usage_recorder()(Usage(
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
            ))
            return result.content

    Raises ``RuntimeError`` if called outside a triage ``Agent.run()`` context.
    """
    fn = _record_usage_var.get()
    if fn is None:
        raise RuntimeError("get_usage_recorder() called outside a triage Agent.run() context.")
    return fn


@dataclass
class _RunState:
    """Per-task run-state for one Agent instance.

    Held behind a ContextVar (not a plain instance attribute) so that
    concurrent ``run()`` calls on the same Agent — each executing in its own
    asyncio Task, hence its own copy-on-write context — never see each
    other's trajectory, state, or checkpoint bookkeeping.
    """

    trajectory: Trajectory = field(default_factory=Trajectory)
    current_state: dict[str, Any] = field(default_factory=dict)
    last_checkpoint_id: str | None = None
    pending_checkpoints: list[Checkpoint] = field(default_factory=list)
    last_ctx: FailureContext | None = None
    run_id: str | None = None
    meter: UsageMeter = field(default_factory=UsageMeter)
    # Saga: (step_index, async_compensator) pairs accumulated during a run iteration.
    # Cleared at the top of each loop iteration; run in reverse order on ROLLBACK.
    compensators: list[tuple[int, Callable[[], Any]]] = field(default_factory=list)


# ── Exceptions ────────────────────────────────────────────────────────────────


class TriageEscalationError(Exception):
    """Raised when a strategy returns RecoveryAction.ESCALATE or max attempts exceeded."""

    def __init__(self, message: str, context: FailureContext) -> None:
        super().__init__(message)
        self.context = context


class TriageAbortError(Exception):
    """Raised when a strategy returns RecoveryAction.ABORT."""

    def __init__(self, reason: str, context: FailureContext | None) -> None:
        super().__init__(reason)
        self.context = context


class TriageSuspendedError(Exception):
    """Raised when a strategy returns RecoveryAction.SUSPEND().

    The run is paused; call ``agent.resume(token, action=...)`` to continue.
    """

    def __init__(self, token: str, run: SuspendedRun) -> None:
        super().__init__(
            f"Run suspended (token={token!r}). "
            f"Call agent.resume({token!r}, action=...) to continue."
        )
        self.token = token
        self.run = run


# ── Agent ─────────────────────────────────────────────────────────────────────


class Agent:
    """Wraps any async callable and adds failure classification + recovery.

    The wrapped function must accept ``record_step`` and optionally
    ``update_state`` keyword arguments::

        async def my_agent(task: str, *, record_step, update_state, **kwargs) -> Any:
            data = fetch_something()
            record_step(Step(index=0, action="fetch", tool_output=data))
            update_state({"data": data})   # persisted into checkpoints
            return result

    Synchronous callables are also accepted — triage runs them via
    ``anyio.to_thread.run_sync()`` so the event loop is never blocked::

        def my_sync_agent(task: str, *, record_step, **kwargs) -> Any:
            ...

    Alternatively, use ``triage.agent.get_recorder()`` inside the agent body
    to avoid changing the function signature.

    Parameters
    ----------
    fn:
        The agent callable to wrap — either ``async def`` or plain ``def``.
    policy:
        Maps each ``FailureType`` to a recovery strategy.
    classifier:
        Classifies failures from the trajectory. Defaults to ``RulesClassifier``.
    checkpoint_store:
        Stores and loads checkpoints. Defaults to ``InMemoryCheckpointStore``.
    max_recovery_attempts:
        Maximum number of recovery loop iterations per ``run()`` call (default 3).
        Each failed attempt + dispatch counts as one iteration.
    max_total_attempts:
        Hard cap on ``len(attempt_history)`` across all failure types. When
        reached, triage escalates regardless of the active strategy. ``None``
        (default) disables this cap and defers entirely to ``max_recovery_attempts``.
    max_recovery_seconds:
        Wall-clock budget for the entire recovery process. If recovery has been
        ongoing for more than this many seconds, triage escalates. ``None``
        (default) disables this cap. The timer starts after the first failure.
    auto_checkpoint:
        If ``True``, saves a checkpoint after every ``record_step()`` call.
    strict_idempotency:
        If ``True``, triage will escalate instead of retrying whenever any step
        in the trajectory has ``idempotent=False``. Default ``False``.
        Use this when your agent has steps that send emails, charge cards, or
        perform other non-reversible side effects.
    tracer:
        Optional OpenTelemetry ``Tracer`` instance. When provided, triage emits
        ``triage.run``, ``triage.classify``, and ``triage.dispatch`` spans for
        every ``run()`` call. When ``None`` (default), triage auto-detects: if
        ``opentelemetry-sdk`` is installed *and* a real tracer provider has been
        configured via ``trace.set_tracer_provider(...)``, the global tracer is
        used automatically. If OTel is not installed or no provider is configured,
        tracing is a silent no-op with zero overhead.
    meter:
        Optional OpenTelemetry ``Meter`` instance for recording metrics
        (``triage.runs``, ``triage.failures``, ``triage.recoveries``,
        ``triage.run.duration``, ``triage.recovery.attempts``). When ``None``
        (default), triage auto-detects a configured ``MeterProvider`` the same
        way ``tracer`` auto-detects a ``TracerProvider``. If OTel metrics is not
        installed or no provider is configured, metrics are a silent no-op.
    circuit_breakers:
        Optional list of ``CircuitBreaker`` instances to notify on every
        successful ``run()`` completion. After a clean return (no failures),
        triage calls ``breaker.record_success()`` on each breaker in order.
        This closes any breaker that was in HALF_OPEN state after a probe,
        without requiring manual success-signalling at the call site. Pass the
        same breaker instances that are wired into ``circuit_breaker()``
        strategy wrappers in the policy.
    suspension_store:
        Store for serializing paused runs when ``RecoveryAction.SUSPEND()``
        is returned.  Defaults to ``InMemorySuspensionStore`` (not durable
        across restarts).  Swap for a Redis-backed store in production so
        tokens survive process restarts.
    on_escalate:
        Optional async callback invoked just before ``TriageEscalationError``
        is raised. Signature::

            async def on_escalate(ctx: FailureContext) -> RecoveryAction | None:
                ...

        Return a ``RecoveryAction`` to override the escalation — triage will
        execute that action instead of raising. Return ``None`` (or omit a
        return) to proceed with the escalation as normal. This is the
        human-in-the-loop hook: pause autonomous execution, notify a human,
        wait for a decision, and return an action (or ``None`` to surface the
        error). Exceptions raised inside ``on_escalate`` are propagated directly
        (unlike lifecycle hooks such as ``on_failure``, which swallow errors).
    max_tokens:
        Maximum total tokens (input + output) allowed per ``run()`` call across
        all LLM calls recorded via ``record_usage()``. When exceeded, triage
        raises ``TriageEscalationError`` before the next recovery attempt.
        ``None`` (default) disables this cap.

        **Important:** enforcement is checked at each failure point, not
        preemptively. An agent that burns tokens but never raises will complete
        regardless of this cap. The check fires *after* the first failure —
        meaning up to one failure's worth of overage is always possible before
        triage intervenes. This is intentional: triage only intercepts at the
        failure boundary, so the cap is a "do not keep retrying after I'm
        already over budget" guard, not a hard token ceiling.
    max_cost_usd:
        Maximum total cost in USD allowed per ``run()`` call. Subject to the
        same failure-point enforcement as ``max_tokens`` above — not a
        preemptive cap. When exceeded, triage raises ``TriageEscalationError``.
        ``None`` (default) disables this cap. Use alongside
        ``record_usage(Usage(cost_usd=...))`` calls in the agent body or via
        the ``LLMClassifier`` auto-reporting.
    on_compensator_error:
        Optional callback invoked when a saga compensator raises. Signature::

            def on_compensator_error(step_index: int, exc: Exception) -> None:
                notify_ops(f"refund for step {step_index} failed: {exc}")

        Called before the warning is logged. The compensator error is still
        swallowed after the callback — compensation is best-effort and the
        checkpoint restore always proceeds. Use this hook to alert, record to
        a dead-letter queue, or increment a metric. Exceptions raised inside
        the hook are themselves swallowed (same as other lifecycle hooks).
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        policy: FailurePolicy,
        classifier: Classifier | None = None,
        checkpoint_store: CheckpointStore | None = None,
        max_recovery_attempts: int = 3,
        max_total_attempts: int | None = None,
        max_recovery_seconds: float | None = None,
        auto_checkpoint: bool = False,
        on_step: Callable[[Step], None] | None = None,
        on_failure: Callable[[FailureContext], None] | None = None,
        on_recovery: Callable[[FailureContext, RecoveryAction], None] | None = None,
        strict_idempotency: bool = False,
        risk_scorer: StepRiskScorer | None = None,
        risk_threshold: float = 0.9,
        tracer: Any = None,
        meter: Any = None,
        circuit_breakers: list[CircuitBreaker] | None = None,
        on_escalate: Callable[[FailureContext], Awaitable[RecoveryAction | None]] | None = None,
        suspension_store: SuspensionStore | None = None,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
        on_compensator_error: Callable[[int, Exception], None] | None = None,
    ) -> None:
        self._fn = fn
        self._fn_is_async_gen = inspect.isasyncgenfunction(fn) or inspect.isasyncgenfunction(
            type(fn).__call__
        )
        self._fn_is_async = not self._fn_is_async_gen and (
            inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(type(fn).__call__)
        )
        self._policy = policy
        self._classifier: Classifier = classifier or RulesClassifier()
        self._checkpoint_store: CheckpointStore = checkpoint_store or InMemoryCheckpointStore()
        self._max_recovery_attempts = max_recovery_attempts
        self._max_total_attempts = max_total_attempts
        self._max_recovery_seconds = max_recovery_seconds
        self._auto_checkpoint = auto_checkpoint
        self._on_step = on_step
        self._on_failure = on_failure
        self._on_recovery = on_recovery
        self._strict_idempotency = strict_idempotency
        self._risk_scorer = risk_scorer
        self._risk_threshold = risk_threshold
        # resolve_tracer() returns explicit tracer if provided, else auto-detects
        # an active OTel provider, else None (no-op path).
        self._tracer = resolve_tracer(tracer)
        self._otel_meter = resolve_meter(meter)
        self._circuit_breakers: list[CircuitBreaker] = list(circuit_breakers or [])
        self._on_escalate = on_escalate
        self._suspension_store: SuspensionStore = suspension_store or InMemorySuspensionStore()
        self._max_tokens = max_tokens
        self._max_cost_usd = max_cost_usd
        self._on_compensator_error = on_compensator_error

        # Per-task run-state, isolated via a ContextVar. asyncio/anyio copy the
        # current Context when spawning a Task, so concurrent run() calls on
        # this same Agent instance — each in its own Task — get independent
        # trajectory/state/checkpoint bookkeeping instead of clobbering a
        # shared instance attribute. See _RunState and the _run_state property.
        self._run_state_var: contextvars.ContextVar[_RunState] = contextvars.ContextVar(
            f"triage_run_state_{id(self)}"
        )

    @property
    def _run_state(self) -> _RunState:
        try:
            return self._run_state_var.get()
        except LookupError:
            state = _RunState()
            self._run_state_var.set(state)
            return state

    @property
    def _trajectory(self) -> Trajectory:
        return self._run_state.trajectory

    @_trajectory.setter
    def _trajectory(self, value: Trajectory) -> None:
        self._run_state.trajectory = value

    @property
    def _current_state(self) -> dict[str, Any]:
        return self._run_state.current_state

    @_current_state.setter
    def _current_state(self, value: dict[str, Any]) -> None:
        self._run_state.current_state = value

    @property
    def _last_checkpoint_id(self) -> str | None:
        return self._run_state.last_checkpoint_id

    @_last_checkpoint_id.setter
    def _last_checkpoint_id(self, value: str | None) -> None:
        self._run_state.last_checkpoint_id = value

    @property
    def _pending_checkpoints(self) -> list[Checkpoint]:
        return self._run_state.pending_checkpoints

    @_pending_checkpoints.setter
    def _pending_checkpoints(self, value: list[Checkpoint]) -> None:
        self._run_state.pending_checkpoints = value

    @property
    def _last_ctx(self) -> FailureContext | None:
        return self._run_state.last_ctx

    @_last_ctx.setter
    def _last_ctx(self, value: FailureContext | None) -> None:
        self._run_state.last_ctx = value

    @property
    def _run_id(self) -> str | None:
        return self._run_state.run_id

    @_run_id.setter
    def _run_id(self, value: str | None) -> None:
        self._run_state.run_id = value

    @property
    def _meter(self) -> UsageMeter:
        return self._run_state.meter

    @property
    def _compensators(self) -> list[tuple[int, Callable[[], Any]]]:
        return self._run_state.compensators

    @_compensators.setter
    def _compensators(self, value: list[tuple[int, Callable[[], Any]]]) -> None:
        self._run_state.compensators = value

    def clone(self) -> Agent:
        """Return a new Agent sharing the same policy, classifier, and checkpoint
        store but with fresh per-run state, independent lifecycle hooks, and its
        own ``_last_ctx``.

        Concurrent ``run()`` calls on a single Agent instance are already safe
        (per-run state is isolated via contextvars) — use ``clone()`` when you
        want a task to have independent hooks or a dedicated checkpoint store
        instead::

            agents = [agent.clone() for _ in tasks]
            results = await asyncio.gather(*[ag.run(t) for ag, t in zip(agents, tasks)])
        """
        return Agent(
            fn=self._fn,
            policy=self._policy,
            classifier=self._classifier,
            checkpoint_store=self._checkpoint_store,
            max_recovery_attempts=self._max_recovery_attempts,
            max_total_attempts=self._max_total_attempts,
            max_recovery_seconds=self._max_recovery_seconds,
            auto_checkpoint=self._auto_checkpoint,
            on_step=self._on_step,
            on_failure=self._on_failure,
            on_recovery=self._on_recovery,
            strict_idempotency=self._strict_idempotency,
            risk_scorer=self._risk_scorer,
            risk_threshold=self._risk_threshold,
            tracer=self._tracer,
            meter=self._otel_meter,
            circuit_breakers=list(self._circuit_breakers),
            on_escalate=self._on_escalate,
            suspension_store=self._suspension_store,
            max_tokens=self._max_tokens,
            max_cost_usd=self._max_cost_usd,
            on_compensator_error=self._on_compensator_error,
        )

    def _build_failure_context(
        self,
        failure_type: FailureType,
        steps: list[Step],
        task: str,
        attempt: int,
        attempt_history: list[tuple[Any, str]],
        exc: Exception,
    ) -> FailureContext:
        """Construct a FailureContext from the current run state.

        Single source of truth — both _run_loop and _stream_loop were previously
        duplicating this eight-field construction verbatim.  Centralising it means
        a new FailureContext field only needs one update site.
        """
        return FailureContext(
            failure_type=failure_type,
            trajectory=steps,
            critical_step_index=max(len(steps) - 1, 0),
            original_task=task,
            last_checkpoint_id=self._last_checkpoint_id,
            raw_error=exc,
            metadata={"attempt_number": attempt, "run_id": self._run_id},
            attempt_history=list(attempt_history),
        )

    async def _handle_failure(
        self,
        exc: Exception,
        task: str,
        attempt: int,
        attempt_history: list[tuple[Any, str]],
        kwargs: dict[str, Any],
        _recovery_start_ref: list[float | None],
    ) -> tuple[dict[str, Any], int, list[tuple[Any, str]], StreamRetryEvent | None]:
        """Classify *exc*, check all budget caps, dispatch the policy, execute the action.

        Returns ``(new_kwargs, new_attempt, new_attempt_history, retry_event)``.
        ``retry_event`` is non-None only in the stream path; ``_run_loop`` ignores it.
        ``_recovery_start_ref`` is a one-element list used as a mutable reference so
        the wall-clock timer persists across loop iterations without a nonlocal.

        Raises ``TriageEscalationError`` / ``TriageAbortError`` / ``TriageSuspendedError``
        on any terminal outcome — the caller's except clause re-raises these.
        """
        # Ensure the terminal exception is reachable from the trajectory so
        # the classifier can match on it.  Two cases:
        #   • No steps recorded: synthesize a sentinel step (existing behaviour).
        #   • Steps recorded but last has no error: attach the exception in-place
        #     so RulesClassifier patterns fire without disturbing the loop-detection
        #     window (appending would push real steps out of the tail window).
        if not self._trajectory.steps:
            self._trajectory.append(
                Step(
                    index=0,
                    action="<no steps recorded>",
                    error=str(exc),
                    exception_type=type(exc).__name__,
                )
            )
        else:
            last = self._trajectory.steps[-1]
            if not last.error:
                last.error = str(exc)
                last.exception_type = type(exc).__name__

        steps = self._trajectory.steps

        # Reuse a child triage agent's classification rather than re-classifying.
        _triage_exc = (TriageEscalationError, TriageAbortError)
        child_escalation = (
            exc.__cause__
            if isinstance(exc.__cause__, _triage_exc)
            else exc.__context__
            if isinstance(exc.__context__, _triage_exc)
            else None
        )

        if child_escalation is not None and child_escalation.context is not None:
            failure_type = child_escalation.context.failure_type
        else:
            with classify_span(self._tracer, self._run_id) as _classify_span:
                aclassify = getattr(self._classifier, "aclassify", None)
                if aclassify is not None:
                    failure_type = await aclassify(self._trajectory, task)
                else:
                    failure_type = await anyio.to_thread.run_sync(
                        self._classifier.classify, self._trajectory, task
                    )
                set_span_classify_result(_classify_span, failure_type.value)

        ctx = self._build_failure_context(failure_type, steps, task, attempt, attempt_history, exc)
        self._last_ctx = ctx

        logger.info(
            "[triage] failure classified",
            extra={
                "triage_event": "failure_classified",
                "failure_type": failure_type.value,
                "step_index": ctx.critical_step_index,
                "attempt": attempt,
                "task": task,
            },
        )
        metrics_record_failure(self._otel_meter, failure_type=failure_type.value)
        if self._on_failure:
            _safe_hook(self._on_failure, ctx)

        # Attempt caps
        total_exceeded = (
            self._max_total_attempts is not None
            and len(attempt_history) >= self._max_total_attempts
        )
        if attempt >= self._max_recovery_attempts or total_exceeded:
            cap = (
                f"max_total_attempts ({self._max_total_attempts})"
                if total_exceeded
                else f"max_recovery_attempts ({self._max_recovery_attempts})"
            )
            raise TriageEscalationError(f"{cap} exceeded after {failure_type.value}.", ctx) from exc

        # Wall-clock recovery budget
        if self._max_recovery_seconds is not None:
            if _recovery_start_ref[0] is None:
                _recovery_start_ref[0] = time.monotonic()
            elif (time.monotonic() - _recovery_start_ref[0]) >= self._max_recovery_seconds:
                raise TriageEscalationError(
                    f"max_recovery_seconds ({self._max_recovery_seconds}s) exceeded.",
                    ctx,
                ) from exc

        # Token and cost budgets
        if self._max_tokens is not None:
            used = self._meter.total_tokens
            if used >= self._max_tokens:
                raise TriageEscalationError(
                    f"max_tokens ({self._max_tokens}) exceeded (used {used} tokens).",
                    ctx,
                ) from exc

        if self._max_cost_usd is not None:
            spent = self._meter.cost_usd
            if spent >= self._max_cost_usd:
                raise TriageEscalationError(
                    f"max_cost_usd ({self._max_cost_usd:.6f}) exceeded (spent ${spent:.6f}).",
                    ctx,
                ) from exc

        with dispatch_span(self._tracer, self._run_id, attempt) as _dispatch_span:
            action = await self._policy.dispatch(ctx)
            if action.kind == "escalate" and self._on_escalate is not None:
                override = await self._on_escalate(ctx)
                if override is not None:
                    action = override
            set_span_dispatch_result(_dispatch_span, action.kind, failure_type.value)

        metrics_record_recovery(
            self._otel_meter,
            failure_type=failure_type.value,
            action_kind=action.kind,
        )
        if action.kind in ("escalate", "abort"):
            metrics_record_recovery_end(self._otel_meter, failure_type=failure_type.value)
        logger.info(
            "[triage] action dispatched",
            extra={
                "triage_event": "action_dispatched",
                "action_kind": action.kind,
                "failure_type": failure_type.value,
                "attempt": attempt,
            },
        )
        if self._on_recovery:
            _safe_hook(self._on_recovery, ctx, action)
        attempt_history.append((failure_type, action.kind))
        attempt += 1

        new_kwargs = await self._execute_action(action, ctx, task, kwargs)

        # Build the StreamRetryEvent now — after execute_action so _triage_hint is set.
        retry_event = StreamRetryEvent(
            attempt=attempt - 1,
            failure_type=failure_type,
            action_kind=action.kind,
            hint=new_kwargs.get("_triage_hint"),
        )
        return new_kwargs, attempt, attempt_history, retry_event

    @contextlib.asynccontextmanager
    async def _orchestrate(
        self,
        task: str,
        *,
        run_id: str | None = None,
        restore_usage: Usage | None = None,
    ) -> AsyncGenerator[None, None]:
        """Shared setup/teardown for run(), stream(), and resume().

        Sets up the run_id, resets the meter and classifier budget, binds the
        three contextvars, wraps the body in the root OTel span, and on the way
        out records span outcome, calls breaker.record_success() on every
        circuit breaker, emits the metrics run-end event, and resets the
        contextvars — regardless of whether the body succeeded or raised.
        """
        self._run_id = run_id if run_id is not None else str(uuid.uuid4())
        self._meter.reset()
        if restore_usage is not None:
            self._meter.record(restore_usage)
        reset_call_count = getattr(self._classifier, "reset_call_count", None)
        if reset_call_count is not None:
            reset_call_count()
        rec_token = _record_step_var.set(self._record_step)
        upd_token = _update_state_var.set(self._update_state)
        usg_token = _record_usage_var.set(self._record_usage)
        cmp_token = _record_compensator_var.set(self._record_compensator)
        _run_start = time.monotonic()
        try:
            async with run_span(self._tracer, self._run_id, task) as _root_span:
                try:
                    yield
                    set_span_run_outcome(_root_span)
                    for breaker in self._circuit_breakers:
                        breaker.record_success()
                    metrics_record_run_end(
                        self._otel_meter,
                        outcome="success",
                        duration_s=time.monotonic() - _run_start,
                    )
                except Exception as exc:
                    set_span_run_outcome(_root_span, error=exc)
                    metrics_record_run_end(
                        self._otel_meter,
                        outcome="error",
                        duration_s=time.monotonic() - _run_start,
                    )
                    raise
                except BaseException:
                    # CancelledError / GeneratorExit: skip record_success() and
                    # breaker update (correct — the run didn't finish), but still
                    # emit a metric so cancelled runs appear in dashboards rather
                    # than being silently dropped. Leave span status as UNSET —
                    # tracing backends surface UNSET spans as "incomplete/cancelled",
                    # which is more accurate than OK or ERROR.
                    metrics_record_run_end(
                        self._otel_meter,
                        outcome="cancelled",
                        duration_s=time.monotonic() - _run_start,
                    )
                    raise
        finally:
            # Guard against cross-context ValueError: if _orchestrate's cleanup
            # runs in a different asyncio Context (e.g. deferred generator finalizer
            # after a caller's `break`), reset() raises ValueError. Swallow it —
            # the ContextVar is unset in the finalizer's copy of the Context, not
            # the caller's, which is correct behaviour.
            try:
                _record_step_var.reset(rec_token)
            except ValueError:
                pass
            try:
                _update_state_var.reset(upd_token)
            except ValueError:
                pass
            try:
                _record_usage_var.reset(usg_token)
            except ValueError:
                pass
            try:
                _record_compensator_var.reset(cmp_token)
            except ValueError:
                pass

    async def run(self, task: str, **kwargs: Any) -> Any:
        """Run the wrapped agent, recovering from failures per the policy."""
        if self._fn_is_async_gen:
            raise TypeError(
                "Agent.run() cannot be used with async-generator callables. "
                "Use agent.stream() instead."
            )
        attempt = 0
        attempt_history: list[tuple[Any, str]] = []

        async with self._orchestrate(task):
            return await self._run_loop(task, attempt, attempt_history, kwargs)

    async def stream(self, task: str, **kwargs: Any) -> AsyncGenerator[Any, None]:
        """Run the wrapped async-generator callable, yielding its output.

        On failure, classifies the exception, dispatches a recovery action,
        yields a ``StreamRetryEvent``, and re-starts the generator with the
        updated kwargs.  The caller should discard accumulated output on
        receiving a ``StreamRetryEvent``.

        All caps (``max_recovery_attempts``, ``max_recovery_seconds``,
        ``max_tokens``, circuit breakers, lifecycle hooks, OTel spans) apply
        exactly as in ``run()``.  Raises ``TriageEscalationError``,
        ``TriageAbortError``, or ``TriageSuspendedError`` on terminal outcomes.

        The wrapped callable must be an ``async def`` generator function
        (uses ``yield``).  Plain coroutine callables should use ``run()``
        instead — calling ``stream()`` on a non-generator raises ``TypeError``.
        """
        if not self._fn_is_async_gen:
            raise TypeError(
                "Agent.stream() requires an async-generator callable (uses yield). "
                "Use agent.run() for regular coroutine callables."
            )

        attempt = 0
        attempt_history: list[tuple[Any, str]] = []

        async with self._orchestrate(task):
            async for item in self._stream_loop(task, attempt, attempt_history, kwargs):
                yield item

    async def _stream_loop(
        self,
        task: str,
        attempt: int,
        attempt_history: list[tuple[Any, str]],
        kwargs: dict[str, Any],
    ) -> AsyncIterator[Any]:
        _recovery_start_ref: list[float | None] = [None]

        while True:
            self._trajectory = Trajectory()
            self._current_state = {}
            self._pending_checkpoints = []
            self._compensators = []

            try:
                async for chunk in self._fn(
                    task,
                    record_step=self._record_step,
                    update_state=self._update_state,
                    record_usage=self._record_usage,
                    record_compensator=self._record_compensator,
                    **kwargs,
                ):
                    yield chunk
                await self._drain_checkpoints()
                return

            except (TriageEscalationError, TriageAbortError, TriageSuspendedError):
                await self._drain_checkpoints()
                raise

            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                await self._drain_checkpoints()

                kwargs, attempt, attempt_history, retry_event = await self._handle_failure(
                    exc, task, attempt, attempt_history, kwargs, _recovery_start_ref
                )
                # Yield the retry event AFTER executing the action (which may
                # have set _triage_hint in kwargs) so the hint is available.
                if retry_event is not None:
                    yield retry_event

    async def resume(self, token: str, *, action: RecoveryAction) -> Any:
        """Resume a previously suspended run.

        Loads the ``SuspendedRun`` from the suspension store, executes
        ``action`` as the human's decision, then continues the recovery loop
        from where it left off.

        The suspended run is deleted from the store after a successful load;
        tokens are single-use.

        Parameters
        ----------
        token:
            The token from ``TriageSuspendedError.token``.
        action:
            The ``RecoveryAction`` chosen by the human.  Common choices:
            ``RecoveryAction.RETRY()`` to try again, ``RecoveryAction.REPLAN(hint="...")``
            to generate a new plan, or ``RecoveryAction.ABORT(reason="...")`` to stop.

        Raises
        ------
        KeyError
            If ``token`` is not found in the suspension store.
        TriageSuspendedError
            If the resumed run is immediately suspended again by the policy.
        TriageEscalationError / TriageAbortError
            If the recovery loop exhausts attempts or the action is ABORT.
        """
        suspended = await self._suspension_store.load(token)
        await self._suspension_store.delete(token)

        ctx = suspended.context
        task = suspended.task
        attempt = suspended.attempt + 1
        attempt_history = list(suspended.attempt_history)

        # Restore run_id so any new checkpoints join the same scoped run;
        # restore usage so budget caps remain accurate across the suspension pause.
        restored_run_id = ctx.metadata.get("run_id") or str(uuid.uuid4())
        async with self._orchestrate(
            task,
            run_id=restored_run_id,
            restore_usage=suspended.usage_snapshot,
        ):
            # Execute the human-supplied action first, then continue
            # the loop exactly as if this were a normal recovery attempt.
            kwargs = await self._execute_action(action, ctx, task, suspended.kwargs)
            return await self._run_loop(task, attempt, attempt_history, kwargs)

    async def _run_loop(
        self,
        task: str,
        attempt: int,
        attempt_history: list[tuple[Any, str]],
        kwargs: dict[str, Any],
    ) -> Any:
        _recovery_start_ref: list[float | None] = [None]

        while True:
            self._trajectory = Trajectory()
            self._current_state = {}
            self._pending_checkpoints = []
            self._compensators = []
            capture_sink = _CaptureSink()
            capture_token = _capture_sink_var.set(capture_sink)

            try:
                if self._fn_is_async:
                    result = await self._fn(
                        task,
                        record_step=self._record_step,
                        update_state=self._update_state,
                        record_usage=self._record_usage,
                        record_compensator=self._record_compensator,
                        **kwargs,
                    )
                else:
                    result = await anyio.to_thread.run_sync(
                        functools.partial(
                            self._fn,
                            task,
                            record_step=self._record_step,
                            update_state=self._update_state,
                            record_usage=self._record_usage,
                            record_compensator=self._record_compensator,
                            **kwargs,
                        )
                    )
                self._harvest_captured_spans(capture_sink, capture_token)
                await self._drain_checkpoints()
                return result

            except (TriageEscalationError, TriageAbortError, TriageSuspendedError):
                await self._drain_checkpoints()
                raise

            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise  # CancelledError, KeyboardInterrupt, GeneratorExit — never recover
                try:
                    self._harvest_captured_spans(capture_sink, capture_token)
                except TriageAbortError:
                    await self._drain_checkpoints()
                    raise
                await self._drain_checkpoints()

                kwargs, attempt, attempt_history, _ = await self._handle_failure(
                    exc, task, attempt, attempt_history, kwargs, _recovery_start_ref
                )
            finally:
                # Covers escalate/abort/suspend/cancel paths that skip harvest, so the
                # sink never leaks into the caller's context. Idempotent.
                _reset_capture_sink(capture_token)

    def _harvest_captured_spans(
        self, sink: _CaptureSink, token: contextvars.Token[_CaptureSink | None]
    ) -> None:
        """End the attempt's span capture and record captured steps.

        Manual ``record_step()`` wins: if the callable recorded any step this
        attempt, captured spans are ignored. Safe to call twice for one attempt.
        """
        _reset_capture_sink(token)
        if not sink.spans:
            return
        spans, sink.spans = sink.spans, []
        if self._trajectory.steps:
            logger.debug(
                "[triage] %d captured span(s) ignored: callable recorded steps itself",
                len(spans),
                extra={"triage_event": "span_capture_ignored"},
            )
            return
        try:
            from triage.observability.otel_ingest import trajectory_from_spans

            steps = trajectory_from_spans(spans, renumber=True).steps
        except Exception:  # missing OTel or an unexpected span shape never breaks recovery
            logger.warning(
                "[triage] span capture conversion failed",
                exc_info=True,
                extra={"triage_event": "span_capture_error"},
            )
            return
        if steps:
            logger.info(
                "[triage] recorded %d step(s) captured from OpenTelemetry spans",
                len(steps),
                extra={"triage_event": "span_capture_harvest"},
            )
        for step in steps:
            self._record_step(step)

    async def _execute_action(
        self,
        action: RecoveryAction,
        ctx: FailureContext,
        task: str,  # noqa: ARG002
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Mutate kwargs and/or state based on the recovery action. Returns new kwargs."""
        new_kwargs = dict(kwargs)

        if action.kind == "retry":
            delay = action.params.get("delay", 0.0)
            if delay:
                logger.info(
                    "[triage] retry backoff",
                    extra={
                        "triage_event": "retry_backoff",
                        "delay_s": delay,
                        "attempt": ctx.metadata["attempt_number"] + 1,
                    },
                )
                await anyio.sleep(delay)
            if "hint" in action.params:
                new_kwargs["_triage_hint"] = action.params["hint"]
            if "inject" in action.params:
                new_kwargs.update(action.params["inject"])

            # Idempotency enforcement: escalate instead of retrying if any
            # executed step was non-idempotent and strict_idempotency is set.
            if self._strict_idempotency:
                non_idempotent = [s for s in ctx.trajectory if not s.idempotent]
                if non_idempotent:
                    names = ", ".join(f"step[{s.index}] {s.action!r}" for s in non_idempotent)
                    raise TriageEscalationError(
                        f"strict_idempotency: cannot retry — non-idempotent steps "
                        f"in trajectory: {names}",
                        ctx,
                    )

        elif action.kind == "replan":
            new_kwargs["_triage_hint"] = action.params.get("hint", "Generate a new plan.")

        elif action.kind == "rollback":
            checkpoint_id = action.params.get("checkpoint_id")
            loaded: Checkpoint | None
            if checkpoint_id:
                loaded = await self._checkpoint_store.load(checkpoint_id)
            else:
                loaded = await self._checkpoint_store.latest(self._run_id)
            if loaded is None:
                raise TriageEscalationError(
                    "ROLLBACK requested but no checkpoint is available.", ctx
                )
            # Run saga compensators in reverse step-index order before restoring state.
            await self._run_compensators()
            checkpoint = loaded
            self._trajectory = Trajectory.from_steps(checkpoint.trajectory_snapshot)
            self._last_checkpoint_id = checkpoint.id
            self._current_state = dict(checkpoint.state)
            new_kwargs["_triage_hint"] = f"Rolled back to checkpoint {checkpoint.id!r}."
            if checkpoint.state:
                new_kwargs["_triage_state"] = checkpoint.state

        elif action.kind == "resume":
            subgoal = action.params.get("from_subgoal")
            if subgoal:
                new_kwargs["_triage_subgoal"] = subgoal

        elif action.kind == "suspend":
            token = make_token()
            suspended = SuspendedRun(
                token=token,
                context=ctx,
                task=task,
                kwargs=dict(new_kwargs),
                attempt=ctx.metadata["attempt_number"],
                attempt_history=list(ctx.attempt_history),
                message=action.params.get("message", ""),
                metadata=action.params.get("metadata") or {},
                usage_snapshot=self._meter.total,
            )
            await self._suspension_store.save(suspended)
            logger.info(
                "[triage] run suspended",
                extra={
                    "triage_event": "run_suspended",
                    "token": token,
                    "failure_type": ctx.failure_type.value,
                    "message": suspended.message,
                },
            )
            raise TriageSuspendedError(token, suspended)

        elif action.kind == "escalate":
            raise TriageEscalationError(action.params.get("message", "Escalated by policy."), ctx)

        elif action.kind == "abort":
            raise TriageAbortError(action.params.get("reason", "Aborted by policy."), ctx)

        # Inject structured TriageContext alongside the legacy scalar kwargs.
        # Agents can use either form; both are always present after a failure.
        new_kwargs["_triage_context"] = TriageContext(
            failure_type=ctx.failure_type,
            attempt_number=ctx.metadata["attempt_number"],
            hint=new_kwargs.get("_triage_hint"),
            subgoal=new_kwargs.get("_triage_subgoal"),
            state=dict(new_kwargs.get("_triage_state", {})),
        )

        logger.info(
            "[triage] attempt start",
            extra={
                "triage_event": "attempt_start",
                "attempt": ctx.metadata["attempt_number"] + 1,
                "action_kind": action.kind,
            },
        )
        return new_kwargs

    def report_misclassification(
        self,
        expected_type: FailureType,
        *,
        store_path: str = "corrections.jsonl",
    ) -> None:
        """Record that the last classification was wrong.

        Call this after ``run()`` raises, passing the correct failure type::

            try:
                await agent.run("task")
            except TriageEscalationError:
                agent.report_misclassification(
                    FailureType.EXTERNAL_FAULT,
                    store_path="corrections.jsonl",
                )

        Appends a labeled entry to ``corrections.jsonl``. Use
        ``RulesClassifier.fit(path)`` to review coverage.
        """
        if self._last_ctx is None:
            raise RuntimeError(
                "No failure context available — call report_misclassification() "
                "after a failed run()."
            )
        from triage.feedback import record_correction
        from triage.taxonomy import FailureType  # local import avoids any circularity

        if not isinstance(expected_type, FailureType):
            raise TypeError(f"expected_type must be a FailureType, got {type(expected_type)!r}")
        record_correction(self._last_ctx, expected_type, store_path=store_path)

    def _record_step(self, step: Step) -> None:
        self._trajectory.append(step)
        if self._on_step:
            _safe_hook(self._on_step, step)
        if self._risk_scorer is not None:
            try:
                risk = self._risk_scorer(step, self._trajectory)
            except Exception as exc:
                logger.warning(
                    "[triage] risk scorer raised — skipping score check",
                    extra={"triage_event": "scorer_error", "error": str(exc)},
                )
            else:
                if risk.score >= self._risk_threshold:
                    raise TriageAbortError(
                        f"step risk score {risk.score:.2f} >= threshold {self._risk_threshold}"
                        + (f": {risk.reason}" if risk.reason else ""),
                        None,
                    )
        if self._auto_checkpoint:
            # Snapshot trajectory eagerly so each queued checkpoint captures
            # the steps recorded so far, not the final trajectory at drain time.
            # State is seeded with the current (carried-forward) state so a step
            # with no following update_state() still records the state as it
            # stood; _update_state() then patches this checkpoint if an
            # update_state() call follows, preserving the documented
            # record_step(...); update_state(...) ordering. make_checkpoint()
            # shallow-copies state (dict(state)), so top-level rebinding of
            # _current_state can't retroactively alter an already-queued
            # checkpoint; nested mutable values are not protected.
            checkpoint = make_checkpoint(
                state=self._current_state,
                trajectory_steps=self._trajectory.steps,
                run_id=self._run_id,
            )
            self._pending_checkpoints.append(checkpoint)

    def _update_state(self, state: dict[str, Any]) -> None:
        self._current_state = dict(state)
        # Patch the most-recent pending checkpoint so its state reflects the
        # update_state() call that follows record_step() in the same step block.
        if self._pending_checkpoints:
            self._pending_checkpoints[-1].state = dict(state)

    def _record_usage(self, usage: Usage) -> None:
        self._meter.record(usage)

    def _record_compensator(self, step_index: int, fn: Callable[[], Any]) -> None:
        self._compensators.append((step_index, fn))

    async def _run_compensators(self) -> None:
        """Run registered saga compensators in reverse step-index order.

        Errors are logged but never abort the rollback — compensation is
        best-effort; the checkpoint restore always proceeds.
        """
        ordered = sorted(self._compensators, key=lambda t: t[0], reverse=True)
        for step_index, fn in ordered:
            try:
                result = fn()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                if self._on_compensator_error:
                    _safe_hook(self._on_compensator_error, step_index, exc)
                logger.warning(
                    "[triage] compensator error",
                    extra={
                        "triage_event": "compensator_error",
                        "step_index": step_index,
                        "error": str(exc),
                    },
                )

    async def _drain_checkpoints(self) -> None:
        pending, self._pending_checkpoints = self._pending_checkpoints, []
        for checkpoint in pending:
            try:
                await self._checkpoint_store.save(checkpoint)
                self._last_checkpoint_id = checkpoint.id
            except Exception as exc:
                logger.warning("[triage] auto_checkpoint failed: %s", exc)

    async def __call__(self, task: str, **kwargs: Any) -> Any:
        return await self.run(task, **kwargs)


def agent(policy: FailurePolicy, **kwargs: Any) -> Callable[[Callable[..., Any]], Agent]:
    """Decorator factory. Wraps an async or sync function with triage recovery.

    Usage::

        @triage.agent(policy=my_policy)
        async def my_agent(task: str, *, record_step, update_state, **kwargs) -> str:
            ...

        @triage.agent(policy=my_policy)
        def my_sync_agent(task: str, *, record_step, **kwargs) -> str:
            ...
    """

    def decorator(fn: Callable[..., Any]) -> Agent:
        return Agent(fn, policy=policy, **kwargs)

    return decorator
