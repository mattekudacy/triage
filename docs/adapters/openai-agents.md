# OpenAI Agents SDK Adapter

```bash
pip install "triage-agent[openai-agents]"
```

```python
from agents import Agent

from triage import FailurePolicy
from triage.adapters.openai_agents import wrap_openai_agents
from triage.strategies.retry import backoff_and_retry

sdk_agent = Agent(name="helper", instructions="...", tools=[...])

policy = FailurePolicy(
    EXTERNAL_FAULT=backoff_and_retry(max_attempts=3),
    default=FailurePolicy.escalate_by_default(),
)

agent = wrap_openai_agents(sdk_agent, policy)
result = await agent.run("your task", max_turns=8)  # result.final_output
```

Keyword arguments to `wrap_openai_agents()` go to `triage.Agent`. Keyword arguments to
`agent.run()` (`context`, `max_turns`, `run_config`, `hooks`, `session`, ...) go to
`Runner.run()`. Your own `RunHooks` still fire.

## What gets recorded

| SDK event | Step |
|---|---|
| Function tool call | one `Step` with `tool_called`, `tool_input`, `tool_output` and `agent_id` |
| Model text | `llm_output`, on its own step or on the tool step it came with |
| Exception from `Runner.run()` | `error` and `exception_type`, plus `metadata["http_status"]` when the exception has a `status_code`. It goes on the failing tool's step, or the last step |
| Model usage | input and output tokens, so `max_tokens` works |

A `risk_scorer` sees each function tool call **before** the tool runs, so it can stop it.

## Things to know

- **A retry runs the whole SDK run again**, including tools that already ran. Set
  `strict_idempotency=True` if your tools have side effects.
- **Recovery hints and subgoals are appended to the task text**, so the model sees them.
  `_triage_state` and `update_state` are not forwarded to the SDK.
- **With a `session`**, each attempt adds its turns to the session history.
- **`RecoveryAction.RETRY(inject=...)`** keys must be valid `Runner.run()` arguments.
- **Most bad tool arguments never fail the run.** By default the SDK sends the error back to
  the model. Use `@function_tool(failure_error_function=None)` if you want a tool exception to
  reach triage.
- **Tool approval:** if the run stops for approval, `agent.run()` returns the SDK `RunResult`
  so you can read `result.interruptions`. Resuming it happens in the SDK, outside triage.
- **Not covered:** `Runner.run_streamed()`, and hosted tools (web search, file search and so
  on), which run on OpenAI's side and do not call tool hooks. `max_cost_usd` does not see
  this adapter's usage, because it records tokens only.

## SDK version

The SDK is pre-1.0 and may break things in minor releases. The adapter uses only
`Runner.run()` and `RunHooks`. Its tests passed against 0.19.0, 0.21.0, 0.22.0, 0.24.0,
0.26.0 and 0.27.0 with a scripted model (no live API calls). An earlier adapter was removed
in v0.7, when the SDK was changing more.
