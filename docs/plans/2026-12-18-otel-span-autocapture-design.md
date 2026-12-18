# Auto-capturing OpenTelemetry spans inside `Agent.run()` — design proposal

**Status: proposal only. Nothing in this document is implemented.** It answers the roadmap item
"Auto-capturing OTel spans inside `Agent.run()`'s lifecycle" (`ROADMAP.md`, "Longer term"), which says
the work needs its own design pass on span-capture timing and de-duplication before
`Agent.__init__`'s stable argument list grows. Implementation waits for the owner to merge this.

Facts below are marked **[read]** (from the source at the cited place), **[probed]** (measured with the
script in the appendix against `opentelemetry-sdk` 1.46.2) or **[untested]**. Recommendations are marked as such.

---

## 1. Where things stand

- `trajectory_from_spans(spans)` is a pure function. The caller wraps their code in `try/finally`,
  reads an exporter, and loops `record_step()` over the result (`examples/otel_trajectory.py`). **[read]**
- That pattern has three sharp edges the example only partly hides:
  1. It needs a shared `InMemorySpanExporter`, and the example calls `exporter.clear()` at the top of each
     attempt to stop retries replaying earlier attempts. With two concurrent `run()` calls on one `Agent`
     (supported since v0.10), one run's `clear()` wipes the other's spans. **[read]**
  2. `trajectory_from_spans` numbers steps with `enumerate()` over the *unfiltered* span list, so
     filtering out irrelevant spans leaves gaps in `Step.index` (four spans, two of them irrelevant, gave indices
     `[1, 3]`). `Trajectory.append()` only warns on non-increasing indices, so gaps are harmless today, but
     merged streams would need contiguous ones. **[read, and probed once]**
  3. Nothing runs the integration unless the user writes the `finally` block, so a callable that raises
     before the block runs still gets the sentinel `<no steps recorded>` step. **[read]** (`agent.py`, `_handle_failure`)
- `Agent` already opens a root `triage.run` span around every run and sets per-run `ContextVar`s for
  `record_step`, `update_state`, `record_usage`, `record_compensator` in `_orchestrate`. **[read]**
- `_run_loop` and `_stream_loop` start each attempt with a fresh `Trajectory()`. **[read]**

## 2. Constraints this design must respect

From `CLAUDE.md`: `Agent.__init__` argument names are stable and the list should not grow for
unproven mechanisms; core imports only stdlib, `anyio`, `pydantic`; OTel stays a lazy optional import;
per-run state lives behind a `ContextVar`; hooks and caps must not be able to break the recovery path;
informational `Step` flags are not enforced.

## 3. What was measured

The appendix script runs against the real SDK. **[probed]**

| Question | Result |
|---|---|
| Are spans started inside the wrapped callable children of `triage.run`? | Yes: same trace id, parent is the root span's id. |
| Same for a **sync** callable run via `anyio.to_thread.run_sync`? | Yes, context propagates into the worker thread. |
| Can a `SpanProcessor` abort the run by raising from `on_end`? | **No.** The SDK logs "Exception while calling SpanProcessor.on_end" and the run continues. |
| Do concurrent runs get separate trace ids? | Yes when each starts at top level. |
| ...and when the caller is already inside its own span? | **No: both runs share the caller's trace id**, so filtering by trace id cannot tell runs apart. |
| Can `on_end` see a `ContextVar` the run set? | Yes. Two concurrent runs each saw their own value. |

**[untested]:** spans that end after the callable returns (background tasks, a framework's own flush);
a framework that hands work to a plain `ThreadPoolExecutor` (does not copy context, so its spans would
not be children of the run); async-generator callables used with `stream()`; behaviour with the API
package installed but no SDK.

## 4. The design questions

**Q1. How does `Agent` get hold of the spans?** It cannot read an exporter, because it does not own one.

**Q2. How are spans scoped to one run and one attempt?** Trace id is not enough (section 3).

**Q3. When are they turned into steps?** A span can only be converted once it has ended.

**Q4. What if the callable also calls `record_step()` itself?**

**Q5. What is the public surface?**

**Q6. What happens to `on_step`, the risk scorer and `auto_checkpoint`,** which today all fire inside
`_record_step`?

## 5. Options

### Q1/Q2: capture mechanism

| Option | How | Verdict |
|---|---|---|
| A. Agent installs its own `SpanProcessor` on the global provider | `provider.add_span_processor(...)` in `Agent.__init__` | **Rejected.** Mutates global state from a library; the SDK has no way to remove a processor, so it leaks for the life of the process; the API-only provider has no `add_span_processor` at all. |
| B. User installs a triage `SpanCollector` once; `Agent` publishes a per-run sink in a `ContextVar` | Collector's `on_end` appends to the sink of the run it ends in | **Recommended.** Triage never touches global state. Scoping is exact for any span that ends in a context descended from the run, including the nested-in-a-user-span case (section 3). |
| C. Scope by trace id | Filter finished spans by the root's trace id | **Rejected.** Breaks when the caller is already in a span (probed). |
| D. Scope by ancestry | Track descendants of the root in `on_start` | Not needed given B. Would not rescue spans created without context anyway: they have no parent to follow. |
| E. Keep the user-written pattern, just fix its edges | Docs only | The baseline. Leaves the concurrency hazard in place. |

### Q5: surface and opt-in

- **Recommended: no change to `Agent.__init__`.** Opting in means installing the collector on your tracer
  provider (`provider.add_span_processor(SpanCollector())`, one line). If no collector is installed, the
  sink is never written and behaviour is identical to today. The cost: an `Agent`'s behaviour depends on
  something configured elsewhere ("action at a distance"). Mitigation: log once at `INFO` when a run
  harvests captured steps, and document it.
- **Alternative: an explicit `Agent(span_collector=...)`.** Clearer, but it is the argument growth
  `CLAUDE.md` asks to avoid for an unproven mechanism. It can be added later without breaking anything,
  so deferring it is cheap. **Owner decision (section 8, Q-a).**

### Q3: when to harvest

Recommended: at the end of **each attempt**, in a `finally`, on both the success and failure paths, before
`_handle_failure` classifies. Reasons: classification needs the steps (and today silently falls back to the
sentinel step without them); `on_step` and checkpoints should see steps on success too; the per-attempt
`Trajectory()` reset already gives a natural boundary, so the sink is cleared at the same point.
Spans of the failing tool normally end while the exception unwinds, before the `except` branch runs, so they
are available. Spans that end later are **[untested]** and would be missed.

### Q4: merging with manual `record_step()`

| Policy | Behaviour | Verdict |
|---|---|---|
| Per attempt, **manual wins** | If the callable recorded at least one step this attempt, captured spans are ignored for that attempt (debug log); otherwise captured steps are used | **Recommended for v1.** Never duplicates, never drops. Gives up mixing the two sources. |
| Fuzzy de-duplication | Drop a captured step that matches a manual one on tool name and input | **Rejected.** A repeated identical call is exactly what `LOOP_DETECTED` looks for; fuzzy matching would delete it. |
| Match by span id | Stamp manual steps with the current span id | Not reliable: `record_step` is usually called outside the tool span, so the current span is a parent, not the tool span. Could be an opt-in later (`Step.metadata["otel_span_id"]` set by the user). |
| Append both | Concatenate | **Rejected.** Duplicates every tool call. |

### Q6: hooks, risk scoring, checkpoints

- Captured steps are fed through the same `_record_step` path at harvest, so `on_step` fires and
  checkpoints are written.
- **The risk scorer cannot gate mid-run for captured steps.** A processor cannot abort a run (section 3), and
  harvest happens after the work. A step scored `>= risk_threshold` would raise `TriageAbortError` at
  harvest time, after the tool already ran. This must be documented plainly: for pre-execution blocking,
  keep manual `record_step()` or use the Claude plugin's `PreToolUse` hook. **Owner decision (Q-c):**
  score captured steps at harvest anyway (it can still stop *further recovery*), or skip scoring them.
- `update_state()` is manual and has no span equivalent, so checkpoints written from captured steps carry
  whatever state was set manually, usually none. Rollback then restores little. Document it.

## 6. Recommended design (summary)

1. New module `triage/observability/otel_capture.py` with `SpanCollector` (a `SpanProcessor`). Lazy OTel
   import like its siblings; importing it without OTel does not fail.
2. `Agent._orchestrate` sets a module-level `ContextVar` holding a per-run list, as it does for the other
   injected callbacks. Cleared at the start of each attempt.
3. `SpanCollector.on_end` appends the ended span to the current run's list, if any, up to a cap
   (`max_spans`, proposed 10,000; stop collecting and log a warning beyond it).
4. At the end of each attempt, if the callable recorded no steps, `Agent` converts the list with
   `trajectory_from_spans(..., renumber=True)` (a new keyword so indices are contiguous from 0) and
   records each step through `_record_step`.
5. No new `Agent.__init__` argument. `trajectory_from_spans` keeps its current behaviour by default.

Estimated size: one new module (~80 lines), roughly 20 lines in `agent.py`, one keyword on
`trajectory_from_spans`, docs and the example rewritten to the two-line form.

## 7. Alternatives and what they cost

- **Do nothing:** keeps the concurrency hazard and the boilerplate; costs nothing.
- **Fix only the example** (per-run exporter, contiguous indices): removes the hazard for people who copy
  the example, without new API. A reasonable smaller step if this proposal is judged too large.
- **A framework adapter per library** instead of generic spans: more accurate, but it is the per-framework
  maintenance this project already dropped for CrewAI.

## 8. Open questions for the owner

- **Q-a.** Opt in by installing the collector (no new argument), or an explicit `Agent(span_collector=...)`?
- **Q-b.** Is "manual wins per attempt" acceptable for v1, given it cannot mix sources?
- **Q-c.** Risk-score captured steps at harvest, or skip scoring them?
- **Q-d.** Harvest on success paths too (recommended), or only when a run fails?
- **Q-e.** Should `stream()` be in v1? Its generator can be abandoned mid-way, which makes the harvest point
  less clear; the proposal could ship for `run()` only.

## 9. Test plan if approved

No OTel needed for the no-op case; the rest use `InMemory`-style collectors from the SDK.

1. No collector installed: behaviour unchanged (existing tests pass untouched).
2. Collector installed, callable records nothing: failure is classified from captured steps, retry
   succeeds, and the second attempt does not contain the first attempt's steps.
3. Two concurrent `run()` calls on one `Agent`: each trajectory holds only its own spans.
4. The same, with both runs started inside one user span (shared trace id).
5. Sync callable in a worker thread.
6. Callable records manual steps: captured spans ignored, no duplicates.
7. A span that raises in the collector does not affect the run.
8. `max_spans` cap reached: warning logged, run continues.
9. Indices contiguous from 0 after `renumber=True`.
10. A callable that raises before any span: the sentinel step still appears.

## 10. Not covered

Spans that end after the attempt; context-dropping thread pools; `stream()` details; OTel metrics;
any change to `RulesClassifier`. The GenAI semantic conventions are still Development-stability, so field
extraction stays best-effort, as `otel_ingest.py`'s docstring already says.

---

## Appendix: the probe

Run from the repo root with `pip install triage-agent[otel]` and `PYTHONPATH=.`. Output seen on
2026-12-18 with `opentelemetry-sdk` 1.46.2 is summarised in section 3.

```python
import asyncio, contextvars
from opentelemetry.sdk.trace import TracerProvider, SpanProcessor
import triage

seen = []  # (name, trace_id, parent_span_id, run_var_at_on_end, span_id)
RUN_VAR = contextvars.ContextVar("run_var")

class Probe(SpanProcessor):
    def on_end(self, span):
        seen.append((span.name, span.context.trace_id,
                     span.parent.span_id if span.parent else None,
                     RUN_VAR.get(None), span.context.span_id))
        if span.name == "boom":
            raise RuntimeError("processor raised")

provider = TracerProvider(); provider.add_span_processor(Probe())
tracer = provider.get_tracer("probe")

async def agent_async(task, *, record_step, **kw):
    RUN_VAR.set(task)
    with tracer.start_as_current_span("tool-a"): pass
    with tracer.start_as_current_span("boom"): pass
    return "ok"

def agent_sync(task, *, record_step, **kw):
    with tracer.start_as_current_span("tool-sync"): pass
    return "ok"

async def main():
    pol = triage.FailurePolicy(default=triage.FailurePolicy.escalate_by_default())
    a = triage.Agent(agent_async, policy=pol, tracer=tracer)
    await a.run("t1")
    root = [s for s in seen if s[0] == "triage.run"][0]
    kids = [s for s in seen if s[0] in ("tool-a", "boom")]
    print("children of triage.run:", all(k[1] == root[1] and k[2] == root[4] for k in kids))
    seen.clear()
    await triage.Agent(agent_sync, policy=pol, tracer=tracer).run("t2")
    seen.clear()
    await asyncio.gather(a.run("c1"), a.run("c2"))
    print("distinct traces:", len({s[1] for s in seen if s[0] == "triage.run"}) == 2)
    seen.clear()
    with tracer.start_as_current_span("user-outer"):
        await asyncio.gather(a.run("n1"), a.run("n2"))
    print("shared trace when nested:", len({s[1] for s in seen if s[0] == "triage.run"}) == 1)
    print("contextvar at on_end:", sorted(s[3] for s in seen if s[0] == "tool-a"))

asyncio.run(main())
```
