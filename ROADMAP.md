# triage-agent Roadmap

`triage-agent` wraps async agent callables, classifies failure by type, and routes each
type to a recovery strategy. This document tracks what has shipped and what comes next.

---

## Done (v0.1–v0.23)

| Version | Feature                           | Description                                                                                                                                                                                                                   |
| ------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v0.1    | Initial release                   | Core taxonomy (9 failure types), trajectory, checkpoint, RulesClassifier, policy, and agent                                                                                                                                   |
| v0.2    | Public API stability              | Stable FailureType / RecoveryAction / FailurePolicy / Agent / CheckpointStore signatures                                                                                                                                      |
| v0.3    | HybridClassifier + state          | HybridClassifier (rules → LLM fallback); agent state persisted in checkpoints; async LLMClassifier                                                                                                                            |
| v0.4    | Recovery control                  | `max_total_attempts`, `Agent.clone()`, `FailurePolicy.chain()`, `TriageContext`, `contextvars` injection                                                                                                                      |
| v0.5    | Type safety + testing             | PEP 561 `py.typed` marker; `CancelledError` propagation; `triage.testing` utilities                                                                                                                                           |
| v0.6    | TIMEOUT type + hooks              | `TIMEOUT` failure type with `RulesClassifier` detection; `on_step` / `on_failure` / `on_recovery` lifecycle hooks                                                                                                             |
| v0.7    | Taxonomy cleanup + bench          | Removed two ambiguous failure types; `triage.bench` eval harness; `Step.idempotent` flag                                                                                                                                      |
| v0.8    | Safety + feedback                 | `strict_idempotency`, `max_recovery_seconds`, structured event logs, misclassification feedback loop, YAML/TOML policy loading                                                                                                |
| v0.9    | Framework patterns + risk scoring | Per-SDK error patterns (`openai` / `anthropic` / `langgraph`); step-level risk scoring with abort threshold                                                                                                                   |
| v0.10   | Concurrent runs                   | Per-run state via `ContextVar`; two concurrent `run()` calls on the same `Agent` instance are now safe                                                                                                                        |
| v0.11   | Resilience improvements           | Concurrency-safe `InMemoryCheckpointStore`; LLM retry on transient errors; `HybridClassifier` LLM call cap per run                                                                                                            |
| v0.12   | Fuzzy loop detection              | Loop detection via `difflib.SequenceMatcher`; catches gradual query drift without new dependencies                                                                                                                            |
| v0.13   | Run-scoped checkpoints + sequence | Checkpoints carry `run_id`; rollback stays within a run; `FailurePolicy.sequence()` for ordered strategy escalation                                                                                                           |
| v0.14   | OpenTelemetry spans               | `triage.run` / `triage.classify` / `triage.dispatch` spans; lazy OTel import; `tracer=` on `Agent`                                                                                                                            |
| v0.15   | Cost/token budgets                | `max_tokens` / `max_cost_usd` caps; `UsageMeter`; `LLMClassifier` auto-reports token usage                                                                                                                                    |
| v0.16   | Circuit breaker                   | `CircuitBreaker` with CLOSED / OPEN / HALF_OPEN states; `circuit_breaker()` strategy wrapper                                                                                                                                  |
| v0.17   | Human-in-the-loop pause/resume    | `RecoveryAction.SUSPEND`; `SuspensionStore` protocol; `Agent.resume(token, action=...)`; `InMemorySuspensionStore` default                                                                                                    |
| v0.18   | Failure distribution example      | `examples/failure_distribution.py` + `docs/examples/failure-distribution.md`; aggregates OTel span attributes into per-type frequency and recovery-rate table; no new library code                                            |
| v0.19   | Native sync-agent support         | Plain `def` callables accepted by `Agent`; run via `anyio.to_thread.run_sync()`; all policy, checkpointing, hooks, and ContextVar injection unchanged                                                                         |
| v0.20   | Persistent circuit breaker state  | `BreakerStore` protocol + `RedisBreakerStore`; `CircuitBreaker(store=...)` shares OPEN/HALF_OPEN state across workers and survives process restarts; switches to wall-clock timestamps automatically when a store is attached |
| v0.21   | Streaming agent support           | `Agent.stream()` for async-generator callables; `StreamRetryEvent` yielded at retry boundaries; `Step.partial` flag; type guard between `run()` and `stream()`                                                                |
| v0.22   | Redis suspension store            | `RedisSuspensionStore` — durable human-in-the-loop pause/resume backed by Redis; `key_prefix` and `ttl_seconds` options; reuses `serialize_run`/`deserialize_run`                                                            |
| v0.23   | Cost model for `max_cost_usd`     | `triage.pricing` module with per-model price table (Anthropic models); `LLMClassifier._report_usage()` auto-populates `cost_usd` from token counts; `lookup_cost()` public override hook                                     |
| v0.24   | Saga / compensating rollback      | `record_compensator(step_index, fn)` injected kwarg + `get_compensator_recorder()` contextvar; on ROLLBACK, compensators run in reverse step-index order before checkpoint restore; errors swallowed and logged; `triage/strategies/saga.py` |

---

## Next (no version assigned yet)

Items are grouped by urgency. Within each group, order is rough priority.

### Feature completeness

- ~~**OpenAI Agents SDK adapter**~~ — built as `wrap_openai_agents()`. The SDK is still 0.x,
  so the adapter uses only `Runner.run()` and `RunHooks` and requires
  `openai-agents>=0.19,<1`. Tested with a scripted model, not yet against a live one. Not
  covered yet: `Runner.run_streamed()`, cost in USD for `max_cost_usd`, and resuming a
  tool-approval interruption inside triage.
- ~~**Run `scripts/mast_mode_pilot_accuracy.py` against a real model, rerun it, add negative
  examples**~~ — closed 2026-12-18 as a finished pilot, not a solved problem. First run
  (`gpt-oss:120b`): 4/5 recall across the 3 piloted MAST modes. Rerun twice with
  `--repeats 5` (`gpt-oss-120b` on Groq, run by the owner): recall 23/25 then 24/25, and the
  one recurring miss (`github/copilot-cli#1180`, 1.4) is unstable, 7/10 pooled. The negatives
  are the finding: on two real cited entries where the right answer is `none`, the model
  named a mode in 6 of 10 asks in the second run, the harder one (crewAI#8088) 5 of 5, and
  the easier one (LibreChat#12726) flipped between runs (wrong 4/5, then right 4/5). Two
  entries is not a false-positive rate. See `docs/concepts/multi-agent-failures.md`'s
  "Negatives and rerun support" and the two rerun sections. Follow-ups, each its own item
  under "Longer term": more negatives, and a prompt experiment.
- ~~**Run `scripts/hybrid_ambiguity_accuracy.py` against a real model**~~ — done, scored
  once against `gpt-oss:120b`. Result is worse than expected: **100% override rate**
  (12/12) on the `unknown_labeled` group — every genuinely-unknown entry `RulesClassifier`
  correctly left as `UNKNOWN` got turned into a confident wrong guess by the LLM fallback,
  clustering hard on `external_fault` as a catch-all. `tricky_but_classifiable` recall was
  100% (4/4) — the recall-gap side of the story holds up. See `docs/known-limitations.md`'s
  updated "close the recall gap, but not the precision gap" section.
- ~~**Try a prompt-only fix: tell `LLMClassifier` explicitly that `unknown` is a correct
  answer**~~ — tried, shipped, re-measured, negative result. `_SYSTEM_PROMPT` already
  listed `unknown` as one of nine categories; the fix added explicit guidance that it's
  the correct answer when the trajectory doesn't clearly support another category. The
  override rate did not move (12/12 = 100%, before and after — one wrong guess shifted
  label, none moved to `unknown`), and corpus D's routing-sensitive recall held steady
  too (no regression, but no gain). Kept in the prompt — harmless — but do not read it
  as a fix. See `docs/known-limitations.md`'s updated section for the full before/after.
  Conclusion: this needs a confidence signal the caller can act on programmatically, not
  more prompt wording — prompt-only nudging doesn't move this model off its bias toward
  a specific-sounding guess.
- ~~**Fix `HybridClassifier` overriding a correct rules-`UNKNOWN` with a confident wrong
  guess (Option B: LLM self-reported confidence)**~~ — built. `ClassificationResult`,
  `LLMClassifier.classify_with_confidence()` / `aclassify_with_confidence()`, and
  `HybridClassifier(confidence_threshold=...)` ship the mechanism: a rules-`UNKNOWN`
  now only escalates to a trusted LLM answer when its self-reported confidence clears
  the threshold, otherwise it returns `UNKNOWN` instead of a guess. `confidence_threshold`
  defaults to `None` — zero behavior change for every existing caller unless explicitly
  set. 22 new test cases added (18 new test functions, one parametrized ×5) across
  `test_classifier_llm.py` and `test_classifier_hybrid.py`, one of which caught a real
  parsing bug before it shipped (a missing `-` in the confidence regex silently turned
  `-0.3` into `0.3` instead of clamping it to `0.0` — fixed). `mypy --strict` clean, no
  regressions in the full suite (824 passed, 2 skipped — unrelated missing
  `langchain`/`langgraph` extras). **Not done yet: picking and
  calibrating an actual `confidence_threshold` value against real data** —
  `scripts/hybrid_ambiguity_accuracy.py --confidence-threshold FLOAT` scores the
  override-rate/recall tradeoff at a given value against the ambiguous corpus, but no
  run has been done yet (needs a real LLM backend this environment can't reach — see
  Codespace/Ollama Cloud workflow used elsewhere in this doc's history). Until a
  threshold is chosen and measured, `known-limitations.md`'s "guilty until proven
  innocent" guidance for `HybridClassifier`'s *default* (ungated) behavior still stands
  — the mechanism existing doesn't help until someone turns it on with a real number.
  **Measured 2026-12-11 (`openai/gpt-oss-120b`, Groq): negative result.** No threshold is
  recommended and the default stays `None`. See `docs/known-limitations.md`'s "A confidence
  threshold does not close the precision gap either".
- ~~**MCP JSON-RPC error-code extraction helper**~~ — built as `mcp_error_metadata(exc)`
  in `triage/mcp_errors.py`: reads `McpError.error.code` (mcp 1.x) or `MCPError.error.code`
  (mcp 2.x) into `Step.metadata["json_rpc_code"]`. Limit found while testing: on official
  Python SDK servers, failed tool calls return an error result, not a JSON-RPC error, so
  there is no code to read for them.

### SystemOneClassifier (Jev / Laya) — built, not yet measured

TypeSafe AI's Jev (released 2026-09-15, still waitlisted as of this writing) is a
"System One" decision model: you send it program state plus typed questions and get
back typed answers with calibrated-confidence probabilities, instead of free text to
parse. Laya (Apache-2.0, ~421M params, runs locally via `laya-serve`) speaks the same
API shape and needs no waitlist or key — same relationship Ollama has to Anthropic in
`LLMClassifier` today.

- ~~**`SystemOneClassifier`**~~ — built in `triage/classifier/systemone.py`: one pick-one
  question over the 9 `FailureType` values, hosted Jev by default, `base_url=` for local
  `laya-serve`. Uses the standard library, so no new extra. Checked against the HTTP layer of
  Laya 0.6.0 with a stand-in for the model, and against TypeSafe's published API docs.
- ~~**Measure `SystemOneClassifier` on hosted Jev**~~ — done 2026-12-13 by the owner,
  training data only, **negative result**: ungated it overrides 54/57 true unknowns, and the
  best-scoring threshold (0.975) still overrides 25/57 while losing 3 of 12 recoveries. No
  threshold recommended; `confidence_threshold` stays `None`. D and E not scored. See
  `docs/known-limitations.md`'s "Hosted Jev's probabilities do not close it either".
- **Measure `SystemOneClassifier` on local Laya** — not done. With `laya-serve` running:
  `TRIAGE_SYSTEMONE_BASE_URL=http://localhost:8000 PYTHONPATH=. python
  scripts/hybrid_ambiguity_accuracy.py --systemone --sweep --repeats 3 --out systemone_sweep.json`.
  Also check the printed usage block for truncation: the question has to fit Laya's option
  budget, and the English checkpoint reads only 512 tokens.
- ~~**Confidence-gated `HybridClassifier` fallback**~~ — the mechanism shipped already
  (see "Feature completeness" above), built against `LLMClassifier`'s own self-reported
  confidence (Option B) rather than waiting on `SystemOneClassifier`. `HybridClassifier(
  confidence_threshold=...)` is classifier-agnostic — it checks for `classify_with_
  confidence()` via `getattr`, so `SystemOneClassifier` plugs into the exact same gate
  for free once built, by defining that same method. No separate gating mechanism needed
  here anymore; `SystemOneClassifier`'s job is a (hopefully better-calibrated) confidence
  *source*, not a new consumer.
- ~~**Calibrate the threshold against our own corpora**~~ — done for `LLMClassifier` with
  one model, negative result (see "Feature completeness" above). D and E are used up for
  this question. Hosted Jev's probability was then swept on training data with the same negative result; local Laya is still unmeasured.
- **A CI-enforceable accuracy floor for the semantic classifier** — not possible today
  because LLM answers vary run to run. If Laya's answers are stable enough, this
  becomes possible for the first time, pinned to a specific Laya model version.
- **Feed into the MAST phase 3 pilot measurement** — a confidence score lets the pilot
  scorer report "ambiguous between 2.4/2.5" instead of forcing one label, matching what
  the corpus sourcing already found by hand.
- ~~**Jev's rate in `triage/pricing.py`**~~ — added: $0.042 per million input tokens,
  output free (TypeSafe's published rate, checked 2026-12-14), so `max_cost_usd` counts
  hosted Jev calls. Not checked against a live Jev response or invoice.
- ~~**Feed `record_correction()` results into threshold recalibration**~~ — built as
  `calibrate_threshold()` in `triage/calibration.py`. Tested with stub models only: not yet run
  against a real model or real corrections. Not covered: applying the value automatically,
  repeated model calls to average out run-to-run noise, and reading the rotated `.1` file.
- **Smaller/optional:** expose confidence via an optional duck-typed method rather than changing
  `classify()`'s stable return type.
- **Explicitly not planned:** Jev as a `StepRiskScorer` backend (contract is
  sync/no-API-calls/<1ms; no System One model meets that); Jev choosing the
  `RecoveryAction` (policy must stay deterministic); Jev as the `Agent()` *default*
  classifier (breaks offline-by-default, reopens the vendor-lock-in issue PR #18 just
  fixed, needs a major version bump under the v1.0 stability promise).

### Evidence and positioning

- ~~**Cut a 1.0 with an API stability commitment**~~ — shipped in v1.0.0. Public API
  frozen; breaking changes require a major version bump.

### Longer term

- **Multi-agent failure taxonomy (MAST)** — phases 1 and 2 done (see
  `docs/concepts/multi-agent-failures.md`); phase 3 (extending `LLMClassifier`/a
  semantic classifier to recognize MAST's 12 semantic-only modes) has a pilot result: good
  recall on 3 modes, but the model names a mode when the right answer is `none` (see the
  closed pilot item above). Do not source the remaining 9 modes or add a stable
  `FailureType` member until the two follow-ups below say a prompt can answer `none`.
- **MAST pilot follow-up: more negatives** — real, cited multi-agent trajectories that look
  like a mode but are not one, to the same standard as the positives (transcribed from an
  issue, cause stated). Two exist in `tests/data/mast_pilot_negatives.json`; a rough false-positive
  rate needs roughly 8-10. Untried candidate: crewAI#9040.
- **MAST pilot follow-up: a prompt experiment** — can `scripts/mast_mode_pilot_accuracy.py`'s
  prompt be changed so the model answers `none` on the negatives without losing recall? Needs
  the larger negative set above and a model run, scored with `--repeats` and saved with `--out`.
  Same warning as `HybridClassifier`'s: a prompt-only nudge did not move the override rate
  there.
- **Corpus F (gRPC status codes)** — first slice done 2026-12-18: 9 real cited entries sourced and
  frozen (`tests/data/error_corpus_f.json`), with the mapping hypothesis and a prediction written down
  before any scoring (`docs/known-limitations.md`, "Corpus F scoping"). **Not scored, and `rules.py` does
  not read `grpc_status`.** Only 3 entries are routing-sensitive, too few for a recall claim. Remaining:
  source more routing-sensitive entries (UNIMPLEMENTED and INVALID_ARGUMENT cases), build the mapping from
  the spec table alone, then score once. Tests whether the "protocol spec guarantees a code's meaning"
  signal that worked for JSON-RPC (corpus E) generalizes, or confirms corpus E's HTTP-code finding isn't an
  artifact of that corpus's particular vendor mix.
- **Widening `_HTTP_EXTERNAL_STATUS_CODES` to include 404/400/422** — considered and
  rejected for now. Would recover some of corpus E's routing-sensitive gap, at the
  direct cost of `RulesClassifier`'s 100%-precision-by-construction guarantee. Not a
  free improvement; would need its own corpus to justify.
- **Auto-capturing OTel spans inside `Agent.run()`'s lifecycle** — `otel_ingest.py`'s
  `trajectory_from_spans()` is a pure function today; the caller still loops over
  `trajectory.steps` and calls `record_step()` themselves. Wiring this directly into
  `Agent.run()` (auto-capturing spans around the wrapped callable, merging with manual
  `record_step()` calls without duplicating them) was deliberately deferred — needs its
  own design pass on span-capture timing and de-duplication before `Agent.__init__`'s
  stable arg list grows for it.
  Design merged 2026-12-18 (`docs/plans/2026-12-18-otel-span-autocapture-design.md`); v1
  implemented as `triage/observability/otel_capture.py` with the design's recommended
  defaults (opt-in by installing `SpanCollector`, manual steps win per attempt, captured
  steps risk-scored at harvest, harvest on success and failure, `run()`/`resume()` only).
  Still open: `stream()` support, spans that end after the attempt, an explicit
  `Agent(span_collector=...)`. Unreleased; not yet used outside the tests.

### Watching for adoption signal (no action planned)

- **`RedisSuspensionStore`, `RedisBreakerStore`, `compensating_rollback()`** — shipped
  and tested, marked experimental as of the last release: no known production users yet.
  Not scheduled for further work absent someone reporting a real use case.

