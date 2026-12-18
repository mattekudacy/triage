---
name: using-triage
description: Add failure classification and recovery to an async (or sync) agent with the triage-agent Python library. Use when the user wants to wrap an agent callable so failures are classified by type and routed to retry, replan, rollback or escalate; when writing a FailurePolicy; when wiring record_step, checkpoints or corrections; or when choosing between RulesClassifier, LLMClassifier and HybridClassifier. Not for the Triage Risk Gate hook (that blocks destructive tool calls and needs no code).
---

# Using triage

`triage-agent` (import `triage`) wraps an agent callable, classifies each failure into one of
nine types, and runs the recovery strategy you chose for that type. It wraps frameworks; it
does not replace them.

Install: `pip install triage-agent`. Core needs only `anyio` and `pydantic`; optional extras
(`[openai]`, `[anthropic]`, `[langgraph]`, `[langchain]`, `[openai-agents]`, `[redis]`, `[sqlite]`)
add backends and adapters.

## Minimal working example

```python
import anyio

import triage
from triage.strategies.retry import backoff_and_retry
from triage.taxonomy import Step

calls = {"n": 0}


async def my_agent(task: str, *, record_step, update_state, **kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
        record_step(Step(index=0, action="call api", tool_called="fetch", error="503 Service Unavailable"))
        raise RuntimeError("503 Service Unavailable")
    record_step(Step(index=1, action="call api", tool_called="fetch", tool_output="ok"))
    update_state({"result": "ok"})
    return "ok"


policy = triage.FailurePolicy(
    EXTERNAL_FAULT=backoff_and_retry(max_attempts=3),
    default=triage.FailurePolicy.escalate_by_default(),
)
agent = triage.Agent(my_agent, policy=policy)
print(anyio.run(agent.run, "fetch the report"))  # first call fails with a 503, retried, prints "ok"
```

## How to apply it to the user's agent

1. **Keep their function; add keyword arguments.** triage injects `record_step` and
   `update_state` (plus `record_usage` and `record_compensator`) by keyword. Accept
   `**kwargs` so nothing breaks. To avoid changing the signature, use
   `triage.get_recorder()` / `get_state_updater()` inside the body instead.
2. **Call `record_step(Step(...))` for every tool call or decision**, with `tool_called`,
   `tool_input`, `error` and `llm_output` filled in where known. The classifier can only see
   what was recorded. If the agent raises before recording anything, triage synthesizes a
   placeholder step from the exception text, and classification will be poor.
3. **Write a `FailurePolicy`.** Map `FailureType` names to strategies; anything unlisted
   falls to `default`, and with no `default` triage escalates.
4. **Wrap and run:** `triage.Agent(fn, policy=policy)`, then `await agent.run(task)`. Catch
   `triage.TriageEscalationError` (needs a human) and `triage.TriageAbortError` (hard stop).
   All public APIs are `async`.

## Failure types and sensible default strategies

| Type | Strategy to reach for |
|---|---|
| `EXTERNAL_FAULT`, `TIMEOUT` | `backoff_and_retry()` |
| `WRONG_TOOL_CALLED`, `SCHEMA_MISMATCH` | `retry_with_tool_manifest()` |
| `LOOP_DETECTED`, `CONSTRAINT_IGNORED`, `CONTEXT_OVERFLOW` | `replan(hint=...)` |
| `PLAN_INCOMPLETE` | `resume_from_subgoal()` |
| `UNKNOWN` | escalate (the default) |

Strategies live in `triage.strategies.{retry,replan,rollback,circuit_breaker,saga}`. A strategy
only declares what to do (`RecoveryAction.RETRY / REPLAN / ROLLBACK / RESUME / ESCALATE /
SUSPEND / ABORT`); `Agent` carries it out. On a retry the callable receives `_triage_hint`
and a typed `_triage_context` in its kwargs — read them or the retry repeats the same mistake.

## Choosing a classifier

- **`RulesClassifier` (the default):** deterministic, zero API calls, high precision, but it
  only recognizes structural failures. It **always returns `UNKNOWN`** for `PLAN_INCOMPLETE`
  and `CONTEXT_OVERFLOW`, and on fresh data its recall for `WRONG_TOOL_CALLED` and
  `SCHEMA_MISMATCH` was low (8 to 44 percent depending on the corpus). Record structured codes
  in `Step.metadata` (`http_status`, `json_rpc_code`) when you have them: that is where it
  generalizes best. For MCP errors, `triage.mcp_errors.mcp_error_metadata(exc)` extracts the
  JSON-RPC code.
- **`LLMClassifier` / `HybridClassifier`:** semantic, needs a model backend (Ollama, Groq,
  OpenAI, Anthropic). `HybridClassifier` tries rules first and asks the model only on `UNKNOWN`.
  A model tends to turn a correct `UNKNOWN` into a confident wrong guess, and the
  `confidence_threshold` option measured so far did not fix that. Leave it at its default
  (`None`) unless the user has measured a value on their own data.
- Tell the user honestly which failure types their policy will actually catch with the classifier
  they chose. Do not promise recovery for types the classifier cannot detect.

## Safety and limits worth stating up front

- **Caps are checked after a failure,** not preemptively: `max_tokens`, `max_cost_usd` and
  `max_recovery_seconds` stop further *recovery*, they do not interrupt an agent that never
  raises.
- **Retrying a non-idempotent step can repeat a side effect.** Set `Step(idempotent=True)` only
  for safe, read-only steps, and consider `Agent(strict_idempotency=True)` so triage escalates
  instead of retrying after a non-idempotent step.
- **Rollback restores recorded state, not the outside world.** Use `record_compensator` and
  `compensating_rollback()` to undo side effects before a restore.
- Checkpoints (`checkpoint_store=`, `auto_checkpoint=True`) need `update_state(...)` calls to
  contain anything worth restoring.

## Teaching it from mistakes

When a classification is wrong, record the right type:

```python
agent.report_misclassification(triage.FailureType.EXTERNAL_FAULT)  # appends to corrections.jsonl
```

`RulesClassifier.fit()` and `triage.calibrate_threshold()` read that file. The file holds task
and error text, so treat it like a log. `load_corrections()` returns an empty list for a missing
path, so a typo looks like "nothing recorded".

## Testing an agent wrapped by triage

`triage.testing` has `make_step()`, `RecordingAgent` (an agent that fails a configurable
number of times) and `assert_classifies_as()`. Prefer them to hand-built mocks.

## Do not

- Do not import framework packages into triage's core; adapters (`triage.adapters.langgraph`,
  `langchain`, `openai_agents`) own that.
- Do not claim accuracy numbers for the classifiers beyond what the repo's
  `docs/known-limitations.md` states.
- Do not set `__version__` or publish; releases are automatic from `main`.
