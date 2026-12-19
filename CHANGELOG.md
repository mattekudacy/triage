# Changelog

All notable changes to `triage-agent` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [1.1.0] - 2026-12-19

### Fixed

- **`RulesClassifier.fit()` no longer replays unrelated tool calls as a loop.** Corrections did
  not save `tool_input`, so any three calls to one tool looked identical. Affects entries written
  from now on.

- **`classify_with_confidence()` no longer reads `10%` or `7/10` as full confidence.** The
  parser took the first number and clamped it to 1.0, so a low-confidence reply written as a
  percentage or fraction passed any `confidence_threshold`. `%`, `/N` and `out of N` are now
  scaled.

### Added

- **`scripts/routing_vs_retry_bench.py`: triage vs plain retry on a real model** (roadmap theme 2).
  A model answers a tool-using task through function calling while one real failure from corpora
  D-F is injected per trial; five arms are compared (no recovery, error fed back to the model,
  blind retry, always re-fetch the tool list, triage). Built and tested with a scripted model
  only: **no real-model result yet.**

- **Opt-in OTel span auto-capture in `Agent.run()`** (`triage/observability/otel_capture.py`).
  Install `SpanCollector()` on your tracer provider and a callable that emits spans but never
  calls `record_step()` gets its trajectory built from them, per attempt, on success and failure.
  No new `Agent.__init__` argument. If the callable records any step itself, captured spans are
  ignored for that attempt. Captured steps are risk-scored after the tool ran, so the scorer
  cannot block them. `run()`/`resume()` only: `stream()` is not covered.
  `trajectory_from_spans()` gained `renumber=True` for contiguous `Step.index`. Design:
  `docs/plans/2026-12-18-otel-span-autocapture-design.md`.

- **Corpus F: 9 real gRPC errors with their status codes** (`tests/data/error_corpus_f.json`,
  `scripts/gen_error_corpus_f.py`). Frozen and not scored; `RulesClassifier` ignores `grpc_status`.
  `docs/known-limitations.md` records the mapping hypothesis and prediction first.

- **MAST pilot: `--repeats` and a negatives file.** `scripts/mast_mode_pilot_accuracy.py --repeats N`
  prints how often each answer came back, and scores `tests/data/mast_pilot_negatives.json`
  (two real, cited entries — too few for a false-positive rate). Run once with
  `--repeats 5` against `gpt-oss-120b`: results in `docs/concepts/multi-agent-failures.md`.
  `--out FILE` saves the raw answers.

- **`calibrate_threshold()`** (`triage/calibration.py`) re-asks your semantic classifier about the
  failures saved by `record_correction()` and suggests a `HybridClassifier`
  `confidence_threshold`, or says why the data does not support one. Nothing is applied
  automatically.

- **`record_correction()` now saves what the classifiers read** for each step: exception type,
  agent id, `http_status` / `json_rpc_code`, the start (201 characters) of `llm_output`, and a
  SHA-256 hash of `tool_input`. The `llm_output` excerpt is new text on disk.

- **Hosted Jev calls now count toward `max_cost_usd`.** `triage.pricing` prices `jev-1.x`,
  `jev-latest` and `jev-preview` at $0.042 per million input tokens, output free (TypeSafe's
  published rate, checked 2026-12-14). `SystemOneClassifier` now prices the model named in the
  response rather than the requested one, so local Laya is not billed when asked for a Jev id.

- **`mcp_error_metadata(exc)`** (`triage/mcp_errors.py`) returns
  `{"json_rpc_code": code}` from an MCP `McpError` / `MCPError`, ready to pass to
  `Step(metadata=...)` so `RulesClassifier`'s structured-code matching can use it. Opt-in,
  standard library only. Checked against mcp 1.30.0 and 2.3.0. It does not help with failed
  tool calls on official Python SDK servers, which return an error result and no code.
  `mcp>=1.0` is now in the `dev` extra for its tests.

- **`wrap_openai_agents()`** (`triage/adapters/openai_agents.py`, extra
  `triage-agent[openai-agents]`), an adapter for the OpenAI Agents SDK. It uses only
  `Runner.run()` and `RunHooks`, records one step per tool call, counts token usage, and
  appends recovery hints to the task. Tested against SDK 0.19 to 0.27 with a scripted model;
  not run against a live model.

- **`SystemOneClassifier`** (`triage/classifier/systemone.py`), a semantic classifier over the
  `POST /v1/systemone` protocol spoken by TypeSafe's hosted Jev and the open, local Laya
  (`laya-serve`). It asks one pick-one question over the nine `FailureType` values, and defines
  `aclassify()` and `classify_with_confidence()`, so `HybridClassifier(confidence_threshold=...)`
  works with it unchanged. The confidence is the probability of the chosen option, not the
  response's `confidence` field, which Jev and Laya define differently. Standard library only,
  no new dependency. **Measured on hosted Jev (training data only): negative result, no threshold recommended** — see `docs/known-limitations.md`. Local Laya is unmeasured.
- **`scripts/hybrid_ambiguity_accuracy.py --systemone`** runs `--sweep` / `--score-holdout`
  against `SystemOneClassifier`.
- **`scripts/hybrid_ambiguity_accuracy.py --sweep` / `--score-holdout`.** `--sweep` scores
  every `confidence_threshold` from one set of model calls on training data and suggests one;
  `--score-holdout` scores a chosen value on corpora D and E. Measured with
  `openai/gpt-oss-120b` on Groq, 0.9 was not worth it on held-out data, so no threshold is
  recommended and the default stays `None`.
- **`ClassificationResult`, `LLMClassifier.classify_with_confidence()` /
  `aclassify_with_confidence()`, and `HybridClassifier(confidence_threshold=...)`.**
  Built in direct response to a measured negative result, not speculatively: a prompt-only
  fix (telling `LLMClassifier`'s `_SYSTEM_PROMPT` that `unknown` is a correct answer, not a
  fallback to avoid) was tried first and re-measured against `scripts/hybrid_ambiguity_
  accuracy.py` — it made no difference, still a 100% override rate on genuinely
  out-of-taxonomy trajectories (see `docs/known-limitations.md`). `classify_with_confidence()`
  asks the model for a category *and* a 0.0-1.0 confidence score instead of a category alone,
  parsed conservatively (unmatched category or missing/malformed confidence both resolve to
  `UNKNOWN`/`0.0`, never raise). `HybridClassifier`'s new `confidence_threshold` (default
  `None` — **zero behavior change for every existing caller** unless explicitly set) gates
  the LLM fallback on it: a non-`UNKNOWN` answer below the threshold now returns `UNKNOWN`
  instead of being trusted outright. Falls back silently to the original unconditional
  `classify()`/`aclassify()` path if the wrapped classifier doesn't define a `*_with_confidence`
  method — not an error, since not every `Classifier` has a meaningful confidence to report.
  `scripts/hybrid_ambiguity_accuracy.py --confidence-threshold FLOAT` scores the override-rate/
  recall tradeoff at a given threshold against the same corpus, so a threshold can be picked
  from real data rather than guessed — no default is provided in `HybridClassifier` itself for
  that reason. This model's self-reported confidence has **not** been independently validated
  as calibrated; calibrate against your own labeled data before trusting a threshold in
  production. `docs/concepts/classifiers.md` and `docs/api/classifiers.md` updated.

- **Five measured charts in `README.md`, generated by `scripts/gen_readme_charts.py`** — the
  routing demo, per-corpus accuracy, held-out recall split by group across corpora C/D/E, the
  `Rules`/`LLM`/`Hybrid` recall-vs-misroute comparison, and corpus E's caught-by-signal split.
  Rendered with matplotlib/seaborn (`whitegrid` theme, `deep` palette), now in the `dev` extra
  for this script only — not a runtime dependency of `triage` itself. The generator does not
  transcribe the README's tables: it re-scores corpora A-E through the same `RulesClassifier`
  path `scripts/classifier_accuracy.py` uses and derives the routing demo from
  `bench_synthetic.py`'s own `_task_body`, so a `rules.py` change that moves a held-out number
  moves the charts on the next run and the two cannot silently disagree. The two figures that
  genuinely cannot be recomputed — corpus C's pre-tuning v1.0 score and the
  `LLMClassifier`/`HybridClassifier` runs, which need a live model — are marked `HISTORICAL`
  constants with the document that recorded them. Also adds the corpus E row (69% recall, 100%
  precision) to the README's block table, which had stopped at corpus D, and corrects
  "Nine-block measurement" to ten.

- **MAST phase 3 pilot corpus + experimental scoring script for 3 of the 12 semantic-only
  modes.** Following `docs/concepts/multi-agent-failures.md`'s "Phase 3 scoping" recommendation
  to pilot a small subset before sourcing all twelve, `scripts/gen_mast_pilot_corpus.py`
  generates `tests/data/mast_pilot_corpus.json` (6 entries, real GitHub issues only, same
  discipline as `tests/data/error_corpus_*.json`) for 2.5 Ignored Other Agent's Input, 2.4
  Information Withholding, and 1.4 Loss of Conversation History, and
  `scripts/mast_mode_pilot_accuracy.py` scores an experimental prompt against it —
  **deliberately outside `LLMClassifier`'s stable contract**: its prompt and label set live
  only in the script, `_SYSTEM_PROMPT`/`_parse_response()` are untouched, and `classify()` still
  only ever returns one of the 9 stable `FailureType` members.

  2.5 and 1.4 each got two clean, independently-sourced entries
  ([FlowiseAI/Flowise#3512](https://github.com/FlowiseAI/Flowise/issues/3512),
  [microsoft/autogen#6891](https://github.com/microsoft/autogen/issues/6891) for 2.5;
  [langchain-ai/langgraph#2395](https://github.com/langchain-ai/langgraph/issues/2395),
  [github/copilot-cli#1180](https://github.com/github/copilot-cli/issues/1180) for 1.4). 2.4 got
  only one clean entry
  ([danny-avila/LibreChat#10569](https://github.com/danny-avila/LibreChat/issues/10569)) — its
  second real candidate,
  [openai/openai-agents-python#348](https://github.com/openai/openai-agents-python/issues/348),
  turned out genuinely ambiguous between 2.4 and 2.5 on inspection (the reporter's own account
  doesn't establish which side dropped the information), and is recorded as such rather than
  forced into either label. This is a real finding, not a corpus-building shortfall: it suggests
  2.4/2.5 can be hard to tell apart even from a complete, real trace, which bears on whether
  either could ever be a reliable stable `FailureType` regardless of prompt quality. See
  `docs/concepts/multi-agent-failures.md`'s "Pilot corpus sourced" subsection for the full
  writeup.

  Neither script has been run against a real model — same
  API-key-blocked status as `hybrid_ambiguity_accuracy.py`; no accuracy number is claimed here.
  `tests/test_mast_pilot_corpus.py` adds 8 zero-API-call structural guards on the corpus itself
  (every entry cites a real source, every scored entry uses a piloted mode code, the 2/2/1
  source-count split is pinned so it can't silently drift). `scripts/README.md`'s Benchmarks
  table and corpus-discipline section updated.

- **`LLMClassifier`'s prompt now includes `Step.agent_id` per step, when set** — Phase 3
  scoping's one low-risk, shipped prerequisite (`docs/concepts/multi-agent-failures.md`'s new
  "Phase 3 scoping" section). `_build_prompt()` previously never emitted agent identity, so a
  multi-agent trajectory looked identical to a single-agent one to the LLM — a structural
  blindness that would have made four of the twelve semantic-only MAST modes (1.2 Disobey Role
  Specification, 2.4 Information Withholding, 2.5 Ignored Other Agent's Input, 2.6
  Action-Reasoning Mismatch — all specifically about one agent relative to another) impossible
  to judge regardless of prompt wording. `None` (the default) omits the line entirely — zero
  prompt change for existing single-agent callers. This does **not** add MAST-mode detection by
  itself: `_SYSTEM_PROMPT` and `_parse_response()` are unchanged, so `classify()` still only
  ever returns one of the 9 stable `FailureType` members — see the scoping section for why
  widening that return type is deliberately deferred behind a real measurement, not shipped
  speculatively. See `docs/concepts/classifiers.md`'s "Multi-agent trajectories" section and
  `tests/test_classifier_llm.py::test_prompt_includes_agent_id_when_set`/
  `test_prompt_omits_agent_line_when_agent_id_unset`.

- **`Step.agent_id: str | None = None`** — Phase 1 of the MAST multi-agent alignment scoped in
  `docs/concepts/multi-agent-failures.md`. Records which agent produced a step; optional,
  `None` by default, zero behavior change for existing single-agent callers.
  `triage.observability.otel_ingest.trajectory_from_spans()` now populates it from a span's
  `gen_ai.agent.id` (preferred) or `gen_ai.agent.name` attribute when present — the same
  extraction pattern already used for `tool_called`/`metadata["http_status"]`.

  The finding worth calling out: `RulesClassifier`'s `LOOP_DETECTED` needed **zero changes**
  to catch a step repeated across two different agents (MAST's "Step Repetition"), not the
  small extension originally estimated. `_is_loop_window()` was already agent-identity-agnostic
  — it only ever compared `tool_called`/`tool_input`, because there was no agent field to look
  at — so adding `Step.agent_id` made the existing single-agent matching logic correct for the
  multi-agent case for free. Pinned by
  `test_loop_detected_across_different_agent_ids` in `tests/test_classifier_rules.py`, and
  documented as deliberate (not an oversight to "fix" later) in `rules.py`'s comments and
  `RulesClassifier`'s docstring — see `CLAUDE.md`'s design-decisions section for the full
  rationale on why same-agent-only matching would be the wrong default.

  Also wires `agent_id` through `triage/suspension.py`'s `serialize_run`/`deserialize_run` so
  a suspended run's trajectory round-trips it correctly (`triage/checkpoint/base.py`'s
  checkpoint serialization has a pre-existing, separate gap here — it already didn't round-trip
  `idempotent`/`partial` either, before this change — left as-is since fixing it is unrelated
  to this phase).

- **`docs/concepts/multi-agent-failures.md`** — a design proposal, not implemented, scoping
  what it would take to detect multi-agent failures against the published
  [MAST taxonomy](https://github.com/multi-agent-systems-failure-taxonomy/MAST) (14 failure
  modes, 3 categories, Cemri et al. 2025). Finds `Step`/`Trajectory` has no concept of agent
  identity today — no MAST inter-agent failure mode is representable regardless of classifier
  work, until a `Step.agent_id` field exists. Maps all 14 modes into three groups: 2 already
  covered by existing `FailureType`s with no new code needed (Step Repetition →
  `LOOP_DETECTED`, Premature Termination → `PLAN_INCOMPLETE`), 2 structurally-promising
  candidates worth a real measured prototype (verification-claim mismatch, conversation
  reset), and 10 semantic-only modes that would need an `LLMClassifier` prompt extension.
  Explicitly recommends **no new `FailureType` members** in phase 1, naming the `v0.7`
  `HALLUCINATED_STATE`/`GOAL_DRIFT` removal as the mistake not to repeat — those were added
  without real classifier disambiguation logic behind them. See `docs/known-limitations.md`'s
  new "Multi-agent systems" section for the pointer.

- **`triage.observability.otel_ingest.trajectory_from_spans()`** — build a `Trajectory` from
  OpenTelemetry spans a framework already emits, instead of hand-writing `Step` objects.
  Every prior example had the wrapped agent construct `Step`s itself; this reads spans from
  `InMemorySpanExporter.get_finished_spans()` (or any span batch) and converts them, so
  `record_step()` becomes a replay loop over already-captured spans rather than per-tool-call
  instrumentation. Error extraction (`Step.error`/`exception_type`) uses OTel's stable
  "exception" event convention. Tool extraction (`tool_called`/`tool_input`/`tool_output`) uses
  the GenAI semantic conventions (`gen_ai.tool.name`, `gen_ai.tool.call.arguments`/
  `gen_ai.tool.input`, ...) — flagged explicitly as best-effort, since that spec is still
  Development-stability and has already renamed attributes between revisions; both known key
  spellings are tried. A span carrying the stable `http.response.status_code`/`http.status_code`
  attribute gets it copied into `Step.metadata["http_status"]`, feeding directly into
  `RulesClassifier`'s structured-error-code matching with zero extra code from the caller. Only
  spans that look like meaningful work (a `gen_ai.*` attribute, an HTTP status attribute, or an
  `ERROR` status) become a `Step` by default — pass `include_all=True` to convert every span
  given. Requires `triage-agent[otel]`; raises `RuntimeError` if OTel isn't installed, since
  there's no sensible empty-`Trajectory` fallback for spans you can't actually read.
  See `examples/otel_trajectory.py` / `docs/examples/otel-trajectory.md` for a full runnable
  demo, and `tests/test_observability_otel_ingest.py` (17 tests, all against real
  `opentelemetry-sdk` span objects, not mocks). This is a pure conversion function, not an
  `Agent`-level auto-capture — see `CLAUDE.md`'s design-decisions section for why that's
  deliberately scoped out of this change.

- **Corpus E, scored once — Step 2 of the "Corpus E scoping" plan.** Tests whether the
  structured-error-code matching added below generalizes on fresh sources (MCP capturing
  `json_rpc_code` this time, plus Together AI, Fireworks AI, Replicate, Cerebras, Perplexity,
  DeepSeek, NVIDIA NIM, xAI — all disjoint from A-D). Result: routing-sensitive recall rose to
  44% (4/9), up from corpus D's 8% (1/12) — but the gain is almost entirely the two MCP
  `json_rpc_code` entries. Every fresh HTTP-only vendor's "wrong tool"/"bad schema" failure used
  `404`/`400`/`422`, codes deliberately excluded from the HTTP tables as too ambiguous. The
  structural signal generalizes where a protocol spec guarantees a code's meaning (JSON-RPC);
  it buys nothing where the shared signal is only a coarse, dual-purpose HTTP status. See
  `docs/known-limitations.md`'s "Corpus E scoping" for the full breakdown, `scripts/README.md`
  for the corpus-discipline table update, and `scripts/gen_error_corpus_e.py` for sourcing.

  Corpus E's design deliberately included an adversarial case that paid off: a real MCP server
  (`langgenius/dify#22675`) reused `-32600` ("Invalid Request" per the JSON-RPC spec) for a
  session/auth condition, not a malformed request. It misrouted to `SCHEMA_MISMATCH` on first
  score — the same "generic code reused for an unrelated failure" pattern that dropped
  `OutputParserError` from corpus D. Fixed by dropping `-32600` from `_JSON_RPC_SCHEMA_CODES`,
  keeping only `-32700` (Parse error, which has no such ambiguity), before this floor was
  frozen. 100% precision on corpus E as a result — see
  `test_json_rpc_invalid_request_does_not_fire_schema_mismatch` in
  `tests/test_classifier_rules.py` and `TestCorpusE` in `tests/test_classifier_accuracy.py`.

  Both corpus D and corpus E are now frozen. A corpus F should test a different spec-guaranteed
  signal (gRPC status codes are the next candidate) or confirm this finding isn't an artifact
  of corpus E's particular vendor mix.

- **`RulesClassifier` now checks structured error codes in `Step.metadata`, in addition to
  message-text patterns.** Step 1 of the 3-step plan in `docs/known-limitations.md`'s "Corpus E
  scoping" section — opt-in, additive, no behavior change for callers that never set
  `Step.metadata`. Two keys: `metadata["http_status"]` (int) maps `429/500/502/503` →
  `EXTERNAL_FAULT` and `408/504` → `TIMEOUT` (the latter a net-new capability — no
  message-text or exception-type rule covered an HTTP timeout status anywhere before this);
  `metadata["json_rpc_code"]` (int) maps MCP's JSON-RPC `-32601` → `WRONG_TOOL_CALLED`,
  `-32700` → `SCHEMA_MISMATCH`, `-32603` → `EXTERNAL_FAULT`. Only codes with an
  *unambiguous* single-`FailureType` mapping are matched — JSON-RPC `-32602` ("Invalid
  params", shared by both a bad tool name and a malformed argument shape) and HTTP `404`/`400`
  are deliberately excluded, preserving `RulesClassifier`'s 100%-precision-by-construction
  guarantee rather than turning an ambiguous code into a confident wrong guess. See
  `Step`'s docstring in `triage/taxonomy.py` and `docs/concepts/classifiers.md`'s "Structured
  error codes" section for the usage contract, and `triage/classifier/rules.py`'s module
  docstring for the code tables. Tested with synthetic `Step` objects only when this shipped —
  no corpus dependency. **Update, same [Unreleased] cycle:** `-32600` was originally included
  here too, mapped to `SCHEMA_MISMATCH` per the JSON-RPC spec's "Invalid Request" meaning —
  corpus E (see the entry above) found a real server reusing it for an unrelated condition, so
  it was dropped before release. This entry reflects the corrected mapping, not what first
  shipped.

- **`scripts/hybrid_ambiguity_accuracy.py` + `tests/data/error_corpus_ambiguous.json`** —
  turns the `n=1` finding below (`HybridClassifier` overturning corpus D's one genuinely
  out-of-taxonomy `unknown` entry into a confident wrong guess) into a measured rate. The new
  16-entry corpus (`scripts/gen_error_corpus_ambiguous.py`) has two groups: 12
  `unknown_labeled` entries — real, cited out-of-taxonomy SDK/API errors (IAM/permission
  denial, content-policy blocks, region/export restrictions, account suspension, billing
  lapse, compliance holds) that `RulesClassifier` correctly classifies `UNKNOWN` — and 4
  `tricky_but_classifiable` entries — real `FailureType`s phrased obliquely enough that
  `RulesClassifier` also can't match them, checking the measurement isn't one-sided. The
  script reports `HybridClassifier`'s **override rate** on the first group (lower is better —
  every override is a correct, safe `UNKNOWN` turned into a wrong confident guess) and its
  **recall** on the second (higher is better). Same read-only discipline as
  `llm_classifier_accuracy.py`: never touches `rules.py` or a corpus file, requires an LLM
  API key, not CI-enforced (LLM sampling varies run to run). This is **not** corpus E — see
  `scripts/README.md`'s Corpus discipline for why the two are orthogonal.
  `tests/test_classifier_ambiguity.py` adds 7 zero-API-call regression tests guarding the
  corpus's precondition (every entry must be a `RulesClassifier` `UNKNOWN`, or the
  escalation-to-LLM premise the measurement depends on silently breaks).

### Changed

- **Open by default: measurement scripts and docs no longer default to Anthropic.**
  `RulesClassifier` — the actual default `classifier=` — already made zero API calls to any
  vendor, and `LLMClassifier` was always backend-agnostic (Ollama/Groq/OpenAI via `base_url`, or
  Anthropic without it). What wasn't open by default: every `scripts/*_accuracy.py` harness
  (`llm_classifier_accuracy.py`, `hybrid_ambiguity_accuracy.py`, `mast_mode_pilot_accuracy.py`)
  fell back to an Anthropic model and required `ANTHROPIC_API_KEY` when nothing else was
  configured, and the README/`docs/concepts/classifiers.md`/`triage/classifier/llm.py`
  docstrings all presented Anthropic first, labeled "(default)."

  Each script now resolves its backend via a `_resolve_backend()` helper: an explicit
  `TRIAGE_LLM_BASE_URL` always wins (unchanged), an explicit Anthropic credential with no
  base_url still routes to Anthropic (unchanged — nothing breaks for an existing caller who set
  one), and **with nothing configured at all, it now defaults to local Ollama**
  (`http://localhost:11434/v1`, `llama3.2`) instead of Anthropic. `LLMClassifier.__init__`
  itself is unchanged — it already raises `ValueError` naming all three backend options rather
  than silently picking one, which is the more honest design than defaulting to either vendor;
  only the message's ordering changed (Ollama listed first, with a note that it needs no
  account or key). Docs reordered to match: `docs/concepts/classifiers.md` gained an "Open by
  default" note, README's classifier examples and env-var block lead with Ollama, and
  `CLAUDE.md`'s Optional Extras table adds the previously-missing `[openai]` row ahead of
  `[anthropic]`. See `CLAUDE.md`'s new design-decision entry for the full rationale.

- **MAST phase 2 investigated, negative result — no new `RulesClassifier` rule shipped.**
  `docs/concepts/multi-agent-failures.md`'s phase 1 entry above had named MAST 3.3
  (verification-claim mismatch) and 2.1 (conversation reset) "structurally-promising
  candidates worth a real measured prototype." Designing them against real evidence instead of
  synthetic examples found a reason each one fails, not a generic "too hard":

  - **3.3** splits into two sub-cases. When a false verification claim is followed by a real
    later error (MAST's own ChatDev `textBasedSpaceInvaders` example), every existing
    `RulesClassifier` rule already finds it — each rule scans the *entire* trajectory
    (`for step in steps: ...`), not just the latest step, so the "mismatch" detection would add
    no coverage a fresh trajectory scan doesn't already have. When no error ever surfaces (MAST's
    ChatDev TicTacToe/Sudoku examples: wrong output, clean exit), there is no structural signal
    at all — telling "task actually done" from "agent wrongly claimed done" needs task-specific
    semantic judgment no regex can reach.
  - **2.1** has two independent problems. A `state_hash`-repetition rule would false-positive on
    triage's own intentional `RecoveryAction.ROLLBACK`, which legitimately restores an earlier
    checkpoint's `state_hash` — `Step` has no field distinguishing "reset because of a deliberate
    triage rollback" from "reset because the framework silently restarted." And real-world
    instances carry no error signature to match on at all: two cited, fetched-and-quoted GitHub
    issues, [`microsoft/autogen#1942`](https://github.com/microsoft/autogen/issues/1942) and
    [`langchain-ai/langgraph#6064`](https://github.com/langchain-ai/langgraph/issues/6064), show
    purely behavioral conversation/handoff-loss failures — no exception, no log line, no status
    code.

  Both modes move into the semantic-only bucket (now twelve of fourteen MAST modes, not ten) and
  wait for phase 3's `LLMClassifier` prompt extension. This is a complete, valid phase 2 outcome,
  not a stalled one — shipping a weak or false-positive-prone rule just to have shipped
  *something* would have broken the same 100%-precision-by-construction guarantee every
  message-text and structured-error-code rule in `rules.py` already holds itself to. No `triage/`
  code changed in this entry — see `docs/concepts/multi-agent-failures.md`'s "Investigated for
  phase 2" section, `docs/known-limitations.md`'s "Multi-agent systems" section, and
  `CLAUDE.md`'s design-decisions entry for the full writeup and citations.

- **Marked `RedisSuspensionStore`, `RedisBreakerStore`, and `compensating_rollback()`
  (saga compensators) experimental.** Each is tested but has no known production users as of
  this writing — shipping them wasn't wrong, but presenting them with the same confidence as
  the core classify/recover path overstated how much real-world signal they've gotten. Module
  docstrings in `triage/suspension_redis.py`, `triage/breaker_store.py`, and
  `triage/strategies/saga.py` now say so and ask adopters to open an issue with their use
  case; `README.md`'s suspension section links the caveat. No functional change — nothing
  was removed, deprecated, or had its behavior altered.

- **Measured, for the first time, whether `LLMClassifier`/`HybridClassifier` actually close
  the routing-sensitive gap `RulesClassifier` can't (see the v1.1 entry below).** The
  recommendation to prefer them for routing-sensitive types on unfamiliar stacks had sat in
  the docs as architectural reasoning, not data, all through the v1.1 cycle. Scored corpus D
  with `HybridClassifier(llm=LLMClassifier(model="gpt-oss:120b-cloud"))` (Ollama Cloud, a
  real reasoning model) via `scripts/llm_classifier_accuracy.py`:

  | Classifier | Routing-sensitive recall | Misroutes (of 20) |
  |---|---|---|
  | `RulesClassifier` | 1/12 — 8% | 0 |
  | `LLMClassifier` alone | 9–10/12 — 75–83% (two runs) | 4/20 — 20% |
  | `HybridClassifier` | 10/12 — 83% | 3/20 — 15% |

  The recall claim holds: 8% → 83%. It is not free. `RulesClassifier`'s 100%-precision
  guarantee — every miss falls to safe `UNKNOWN`, never a confident wrong guess — does not
  carry over. `HybridClassifier` misrouted 3 of 20 entries. One of those is a structural
  mechanism, not just model noise: `HybridClassifier.classify()` escalates to the LLM on
  *any* rules `UNKNOWN`, with no way to tell "rules doesn't recognize this wording but
  there's a real answer" from "this genuinely has no answer." Corpus D's one entry with true
  label `unknown` was correctly classified `UNKNOWN` by `RulesClassifier` — the safe, correct
  call — and `HybridClassifier` overturned it into a confident wrong guess in every
  LLM-involving run (`n=1` in corpus D: a confirmed mechanism, not yet a measured rate). The
  remaining 2 misroutes were both in `wrong_tool_called`, at a consistent 6/8 across runs.

  This is a measurement, not a new frozen benchmark: reasoning-model sampling means results
  vary run to run (recall ranged 75–83% across two runs alone), so there is no CI-enforced
  floor for it, unlike `RulesClassifier`'s corpus D floor. README's "Does
  LLMClassifier/HybridClassifier actually close the gap?" and `docs/known-limitations.md`'s
  "LLMClassifier/HybridClassifier close the recall gap, but not the precision gap" carry the
  full table and writeup; `scripts/README.md` points at both.

- **RulesClassifier: pattern pass against corpus C's held-out misses (v1.1) — did not
  generalize to fresh sources.** Full writeup in `docs/known-limitations.md` and
  `CLAUDE.md`; summary here.

  Corpus C (azure-core, Mistral, Cohere, Groq, LiteLLM, Vertex AI, LlamaIndex) was
  genuinely held-out through v1.0 at 52% recall / 100% precision. This pass tuned
  `rules.py` directly against its 13 misses — the act that converts a corpus to
  training data, same as corpus A (v0.25) and corpus B (v0.26) before it. `rules.py`
  gained:
  - ~10 new `_WRONG_TOOL_RE` alternatives (tool-with-name/could-not-find/is-not-a-
    registered-tool/model-does-not-exist/endpoint-not-found/Azure deployment-resource
    shape/"Tool X is not registered")
  - 4 new `_SCHEMA_RE` alternatives (request-body-not-valid-json/unprocessable-entity/
    json-schema-validation/is-invalid-expected/expected-output-to-be-formatted-as)
  - 2 new `_TIMEOUT_RE` alternatives (Vertex AI's "Deadline of Ns exceeded", aiohttp's
    "disconnected after Ns of inactivity")
  - `TooManyRequestsError` added to `_EXTERNAL_EXCEPTION_TYPES`

  Corpus C: 27/27 (100%), corpus B: 20/20 (100%, closing its 2 remaining v0.26
  targets). Both are now training-data regression guards, not held-out measurements.

  **Corpus D** (fresh, disjoint sources: `huggingface_hub`, Ollama, OpenRouter, Model
  Context Protocol, CrewAI, Semantic Kernel, novel phrasings) was generated and scored
  exactly once, immediately after this tuning pass, before any further `rules.py` edit —
  the actual test of whether the new patterns generalized:

  | Group | Corpus C pre-tuning | Corpus D post-tuning |
  |---|---|---|
  | Self-healing (`external_fault`, `timeout`) | 12/14 — 86% | 6/7 — 86% |
  | Routing-sensitive (`wrong_tool_called`, `schema_mismatch`) | 1/12 — 8% | 1/12 — 8% |

  Routing-sensitive recall on corpus D is statistically unchanged from corpus C's
  *pre-tuning* number. The new patterns were narrow string literals keyed to corpus
  C's exact wording (an Azure resource-path shape, `"tool with name 'x' was not
  found in the provided tool definitions"`) and had near-zero overlap with how other
  SDKs phrase the same two failure types (Ollama: `"model 'x' not found, try pulling
  it first"`; MCP: `"Unknown tool: x"` / `"Method not found"`; Semantic Kernel:
  `"Function 'x' not found in any plugin."`; CrewAI: `"Action 'x' don't exist"`).
  Self-healing recall held at 86% on both corpora, consistent with that group
  clustering around a small, largely SDK-shared vocabulary (HTTP codes, "timeout",
  "rate limit") that routing-sensitive failures do not have. Corpus D: 8/20 (40%
  recall), 100% precision.

  One precision defect surfaced and was fixed during the corpus D pass, distinct
  from the recall finding above: the v1.1 patterns had added `OutputParserError` to
  `_SCHEMA_EXCEPTION_TYPES` as a blanket exception-type match for LlamaIndex's
  schema-parsing failures. Corpus D found CrewAI raises an unrelated exception with
  the identical class name for an unrecognized ReAct action — the blanket match
  misrouted it to `SCHEMA_MISMATCH`. Fixed by dropping the exception-type match and
  adding a message pattern specific to LlamaIndex's actual wording
  (`"expected output to be formatted as"`). This is a bug fix, not recall tuning —
  it was applied before this floor was frozen, and corpus D's precision is 100% as a
  result. General lesson kept in `rules.py`'s comments: an exception *class name* is
  not a stable cross-SDK identity; a blanket match on one is exactly as fragile as
  the string patterns above.

  **Implication for the next cycle**, recorded in `docs/known-limitations.md`:
  literal string/regex pattern tuning against one held-out corpus's specific misses
  does not generalize to a different corpus of the same failure types. This is
  evidence about the approach, not just this pattern set. Before spending a corpus E
  on another tuning round, prefer a structural change (matching on field names or
  error-code enums SDKs actually share, rather than free-text message wording) or use
  corpus E to confirm this finding isn't an artifact of corpus D's particular source
  mix.

  `tests/test_classifier_rules.py` gained a "corpus C (v1.1) true positives +
  adversarial near-misses" section pinning every new pattern's motivating case and
  the near-miss found while narrowing it (e.g. "endpoint documentation is not found
  in the wiki" must not fire `WRONG_TOOL_CALLED`; "deployment pipeline was not found"
  must not fire on the Azure resource-path pattern). `tests/test_classifier_accuracy.py`
  gained `TestCorpusD` (mirroring the retired `TestCorpusC` held-out tests) and
  reduced `TestCorpusC`/existing corpus-B tests to regression guards.

- **Held-out accuracy is now reported per failure type, not as one average.**
  The corpus C headline (52% recall) averaged two groups whose value to an
  adopter is opposite, and the aggregate overstated what triage delivers over a
  plain retry loop. Split out:

  | Group | Types | Held-out recall |
  |---|---|---|
  | Self-healing | `external_fault`, `timeout` | 12/14 — 86% |
  | Routing-sensitive | `wrong_tool_called`, `schema_mismatch` | 1/12 — 8% |

  Self-healing failures recover from any retry, so classifying them correctly
  adds nothing over blind retry. Routing-sensitive failures recover only when
  the matched hint reaches the strategy — they are the types
  `scripts/bench_synthetic.py` shows triage winning on, and the only ones where
  classification beats a retry loop. No classifier behaviour changed; this is a
  disclosure fix. README, `docs/known-limitations.md`, `scripts/README.md` and
  `CLAUDE.md` updated to report both numbers together.

### Added

- **Block 6 in `scripts/classifier_accuracy.py`** — prints corpus C recall by
  failure type and by group, so the split above is reproducible rather than
  asserted.
- **Per-group floor ratchets in `tests/test_classifier_accuracy.py`** —
  `CORPUS_C_SELF_HEALING_FLOOR` (0.85) and
  `CORPUS_C_ROUTING_SENSITIVE_FLOOR` (0.08) are guarded separately, so the
  aggregate can no longer rise on the back of the group that doesn't matter.
  A companion test fails if a future corpus entry carries a label in neither
  group. Raising the routing-sensitive floor is the next release's headline
  goal; neither floor may be lowered.

- **`claude-plugin/` — Claude Code plugin (`triage-risk-gate`)** — wraps
  `RulesRiskScorer` as a `PreToolUse` hook for Claude Code sessions: a
  deterministic, zero-API-call allow/ask/deny gate on destructive tool calls
  (`rm -rf`, `drop table`, `send_email`, `charge_card`, ...). Installed
  separately from the `triage-agent` package (not part of the wheel/sdist —
  a Claude Code plugin, not a Python import). See `claude-plugin/README.md`.

- **`scripts/llm_classifier_accuracy.py`** — scores corpus D with
  `RulesClassifier`, `LLMClassifier` alone, and `HybridClassifier` side by
  side, to test (not assume) whether semantic classification closes the
  routing-sensitive gap the v1.1 pattern-tuning pass could not. Read-only
  against corpus D; never touches `rules.py` or a corpus file.

### Fixed

- **`mypy triage/ --strict` failed in CI with a hard parse error, unrelated to any code
  change.** A `numpy` release (pulled in transitively via `langchain_core`, itself a real
  dependency of `triage/adapters/langchain.py` that `mypy` follows into) ships a
  `__init__.pyi` stub using a PEP 695 `type` statement — valid only on Python 3.12+, while
  this project's `[tool.mypy] python_version = "3.10"` target makes that a hard syntax
  error (`Type statement is only supported in Python 3.12 and greater`) that aborts the
  entire run before any real file gets checked. `ignore_missing_imports` (already set for
  `langchain_core`/etc.) only suppresses "stub not found" errors — it doesn't stop mypy
  from parsing a stub it does find. Root-caused by reproducing exactly (Python 3.13 venv,
  `numpy==2.5.3`, matching CI) and tracing the import chain with `mypy --verbose`:
  `langchain_core/embeddings/fake.py` (real, non-stub source) does `import numpy`, and mypy
  parses whatever that reaches regardless of the numpy-specific override tried first (which
  didn't work — the parse happens before mypy consults it). Fixed by adding
  `follow_imports = "skip"` to the override covering `anthropic`/`openai`/`aiosqlite`/
  `redis`/`langgraph`/`langchain`/`langchain_core`: triage/ only calls these libraries'
  public APIs, so treating each as opaque `Any` without mypy recursing into its internal
  source is both safe and sidesteps whatever transitive import chain a future dependency
  bump reaches next. `opentelemetry` deliberately kept out of that override (separate
  block, `ignore_missing_imports` only) — `triage/observability/otel_ingest.py` relies on
  mypy actually resolving `opentelemetry.trace.StatusCode`'s real type, and `skip` there
  would turn a real strict-mode check into a silent `Any` and trip `warn_return_any`
  instead (found while testing this fix, fixed before landing it — not a hypothetical).
  Triggered by a separate, unrelated PR that added `matplotlib`/`seaborn` to the `dev`
  extra for `scripts/gen_readme_charts.py`; `triage/` itself was never at fault. Verified
  against a Python 3.13 venv with the exact CI dependency versions, both before (reproduces
  the failure) and after (clean) this fix.

- **`LLMClassifier` hardcoded `max_tokens=32` for the classification call —
  silently wrong against reasoning models.** `max_tokens` is now a
  constructor parameter (default `32`, unchanged) and reads
  `TRIAGE_LLM_MAX_TOKENS` as a fallback, same convention as `TRIAGE_LLM_MODEL`
  etc. Found by running `scripts/llm_classifier_accuracy.py` against Ollama
  Cloud's `gpt-oss:120b-cloud`: the sanity check failed with no exception
  raised anywhere — the API call succeeded, but `finish_reason` came back
  `"length"` with empty `content`, because a reasoning model can spend the
  entire 32-token budget on hidden reasoning tokens before ever emitting the
  one-word answer. `classify()` returns `UNKNOWN` on that exactly the same as
  it does on a real auth or network failure — genuinely indistinguishable
  without inspecting the raw response, which is what made this take several
  rounds to diagnose. `scripts/llm_classifier_accuracy.py` gained a
  `--max-tokens` flag and its sanity-check failure message now names this as
  a possible cause; `docs/concepts/classifiers.md` documents the parameter
  and the failure mode. Regression tests in `tests/test_classifier_llm.py`
  pin the default, the constructor arg, the env var, precedence between the
  two, that the value actually reaches all four call sites (sync/async ×
  Anthropic/OpenAI-compat), and the truncated-empty-content → `UNKNOWN` path
  itself.

## [1.0.0] - 2026-07-27

### Stability commitment

This release formalises the API stability guarantee. The public API has been
stable since v0.2; 1.0 makes that commitment explicit and durable.

**Stable and frozen (no breaking changes without a major version bump):**
- `FailureType` member names and string values
- `Step`, `Trajectory`, `FailureContext`, `TriageContext` field names and types
- `RecoveryAction` constructor names and keyword argument names
- `FailurePolicy` field names and `_FIELD_MAP` keys
- `Classifier.classify()` signature
- `Agent.__init__` argument names, `Agent.run()`, `Agent.stream()`, `Agent.clone()`
- `CheckpointStore`, `SuspensionStore`, `BreakerStore` protocol method signatures
- Adapter `wrap_langgraph()`, `wrap_langchain()` signatures
- All `triage.__all__` exports

**Not covered by the stability promise** (internal, may change in minor releases):
- `RecoveryAction.params` layout
- `Agent._record_step`, `Agent._trajectory`, `Agent._pending_checkpoints`
- `InMemoryCheckpointStore` internals
- Checkpoint serialisation format

### Added
- **`RulesClassifier` improvements (v0.25–v0.26)** — `_SCHEMA_EXCEPTION_TYPES`
  frozenset (`JSONDecodeError`, `ValidationError`, `OutputParserException`,
  `InvalidArgument`, `SchemaValidationError`) classifies by exception type name
  regardless of message wording. `_BOTOCORE_RE` + `_BOTOCORE_CODE_MAP` parse
  the botocore error envelope (`An error occurred (ErrorCode) when calling ...`)
  and map known code suffixes to failure types.
- **Corpus C held-out accuracy measurement** — 27 entries from azure-core,
  Mistral AI SDK, Cohere, Groq, LiteLLM, Vertex AI (aiplatform SDK), LlamaIndex,
  and novel phrasings. Scored once without editing `rules.py`. Result: **52% recall,
  100% precision** — all 13 misses returned `UNKNOWN`, zero misroutes. Corpus C is
  kept frozen as the genuine generalization benchmark; corpus D is the next
  training/improvement cycle.
- **`triage.testing` module** — `make_step()`, `RecordingAgent`,
  `assert_classifies_as()` (shipped in v0.5, documented here for completeness).
- **`Step.exception_type`** — captures `type(exc).__name__` for classifying exceptions
  whose `str(exc)` is empty (e.g. `asyncio.TimeoutError → ""`).

### Changed
- Version bumped from 0.24.0 to 1.0.0.
- `Development Status` classifier raised from `3 - Alpha` to `5 - Production/Stable`.

---

## [0.24.0] - 2026-07-27

### Added
- **Saga / compensating rollback** — new `triage/strategies/saga.py` with
  `compensating_rollback(checkpoint_id=None)`. Agents register undo callables via the injected
  `record_compensator(step_index, fn)` kwarg or `triage.get_compensator_recorder()`; both sync
  and async compensators are supported. On any `ROLLBACK` action (via `compensating_rollback()`
  or plain `RecoveryAction.ROLLBACK`), `agent.py` runs registered compensators in **reverse
  step-index order** before restoring the checkpoint. Compensator errors are logged
  (`triage_event: "compensator_error"`) but never abort recovery — compensation is best-effort.
  Compensators are in-memory only and cleared at the top of each loop iteration, so retries
  start with an empty list.
- **`on_compensator_error` hook** — `Agent(on_compensator_error=lambda step_index, exc: ...)`
  fires before the compensator warning is logged, for alerting or dead-letter recording. The
  error is still swallowed afterwards; exceptions inside the hook are swallowed too, matching
  the other lifecycle hooks.
- `get_compensator_recorder` added to `triage.__all__`.

---

## [0.23.0] - 2026-07-27

### Added
- **Cost model for `max_cost_usd`** — new `triage/pricing.py`: `PRICE_TABLE` maps model ID
  prefixes to `(input_per_token_usd, output_per_token_usd)` tuples (Anthropic models; rates
  as of 2026-06-24). `lookup_cost(model, input_tokens, output_tokens)` does longest-prefix
  matching, so short IDs (`"claude-haiku-4-5"`) and dated variants
  (`"claude-haiku-4-5-20251001"`) both resolve; unknown models return `0.0`. Patch
  `PRICE_TABLE` at runtime to add custom rates.
- **`LLMClassifier` populates `cost_usd`** — `_report_usage()` now calls `lookup_cost()` and
  passes the result into `Usage`, so `max_cost_usd` enforcement actually fires for
  Anthropic-backend classifiers instead of always accumulating `0.0`.
- **Unknown-model warning** — the first time an unrecognised model is priced, triage logs a
  one-shot `unknown_model_cost` structured warning so a silent `cost_usd = 0.0` is visible.

---

## [0.22.0] - 2026-07-27

### Added
- **`RedisSuspensionStore`** — durable human-in-the-loop pause/resume backed by Redis, so
  suspended runs survive process restarts (`InMemorySuspensionStore` does not). Options:
  `key_prefix` and `ttl_seconds`. Reuses the existing `serialize_run` / `deserialize_run`
  helpers, so no new serialisation format. Requires `pip install "triage-agent[redis]"`.
- `RedisSuspensionStore` added to `triage.__all__` via the lazy `__getattr__` path.

---

## [0.21.0] - 2026-07-26

### Added
- **`Agent.stream()`** — new method for async-generator callables (functions that `yield`).
  On failure, classifies the exception, dispatches a recovery action per the policy, yields
  a `StreamRetryEvent`, then re-starts the generator with updated kwargs. The caller discards
  accumulated output on receiving a `StreamRetryEvent`. All existing caps
  (`max_recovery_attempts`, `max_total_attempts`, `max_recovery_seconds`, `max_tokens`,
  `max_cost_usd`), lifecycle hooks (`on_failure`, `on_recovery`, `on_escalate`), OTel spans,
  metrics, and circuit-breaker success-signalling work unchanged.
- **`StreamRetryEvent` dataclass** — new `triage/streaming.py`: `StreamRetryEvent(attempt,
  failure_type, action_kind, hint)` yielded by `Agent.stream()` at each retry boundary.
  Exported from `triage.__all__`.
- **`Step.partial: bool = False`** — informational flag callers can set on steps that are
  still in-progress mid-stream. Not enforced by triage; available for strategies and hooks
  that inspect `ctx.trajectory`.
- **Type guard between `run()` and `stream()`** — calling `Agent.run()` on an async-generator
  callable raises `TypeError("use agent.stream()")`, and calling `Agent.stream()` on a plain
  coroutine callable raises `TypeError("use agent.run()")`. Detection uses
  `inspect.isasyncgenfunction()` on both the callable and its `__call__` method.

---

## [0.20.0] - 2026-07-25

### Added
- **Persistent circuit breaker state** — new `triage/breaker_store.py`: `BreakerStore` protocol
  (sync, thread-safe, 6 methods) and `RedisBreakerStore` implementation backed by a synchronous
  `redis.Redis` client. `CircuitBreaker` gains an optional `store: BreakerStore | None = None`
  constructor param. When set, all state reads/writes (failure window, OPEN/HALF_OPEN state,
  `opened_at`, probe-in-flight flag) go through the store so the breaker is shared across
  workers and survives process restarts. The in-memory path (no store) is completely unchanged.
- **Wall-clock timestamps on the store path** — `time.monotonic()` is process-local and cannot
  be compared across machines. When `store` is attached, `CircuitBreaker` automatically switches
  to `time.time()` (wall-clock UTC seconds) for all timestamps. The `_now` injectable on all
  public methods continues to work; just pass wall-clock floats when a store is present.
- **`RedisBreakerStore` uses a sorted set for the failure window** — scores are wall-clock
  timestamps; `evict_before()` issues `ZREMRANGEBYSCORE` and `add_failure()` issues `ZADD`
  with a UUID-suffixed member to avoid score collisions. `save()` pipelines the state, `opened_at`,
  and probe-in-flight key writes atomically. Optional `ttl_seconds` param auto-expires all keys
  after each write — useful in serverless environments.
- `BreakerStore`, `RedisBreakerStore` added to `triage.__all__` (lazy-imported via `__getattr__`).

---

## [0.19.0] - 2026-07-23

### Added
- **Native sync-agent support** — `Agent` now accepts plain `def` callables alongside `async def`. Sync functions are run via `anyio.to_thread.run_sync()` so the event loop is never blocked; the full policy loop, classification, checkpointing, lifecycle hooks, and ContextVar injection (`get_recorder()`, `get_state_updater()`, `get_usage_recorder()`) work unchanged. Detection uses `inspect.iscoroutinefunction()` on both the callable and its `__call__` method, so callable class instances with `async __call__` are correctly identified as async. The `@agent` decorator accepts sync functions too.

---

## [0.18.0] - 2026-07-23

### Added
- **Failure distribution example** — `examples/failure_distribution.py` demonstrates aggregating triage's OTel spans into a per-type frequency table across a run population. Reads `triage.classify` span attributes (`triage.failure_type`) and `triage.run` span status codes to compute input counts, failure-type mix, and recovery rate. No new library code — uses only the span attributes shipped in v0.14.
- **Failure distribution docs** — `docs/examples/failure-distribution.md` explains the output columns, recovery outcome detection logic, and how to adapt the pattern to a production OTel backend (Jaeger, Tempo, Honeycomb, etc.). Cross-reference added to the Observability section of `docs/api/agent.md`.

### Fixed
- **OTel SDK compatibility** — `resolve_meter()` now recognises `_ProxyMeterProvider` (the internal name used by newer `opentelemetry-sdk` releases) as a no-op provider, matching the existing `ProxyMeterProvider` guard. OTel observability tests updated to pass `tracer=` / `meter=` explicitly to `Agent()` instead of relying on `set_tracer_provider` / `set_meter_provider`, which newer SDK versions treat as one-shot and warn on subsequent calls.

---

## [0.17.0] - 2026-07-22

### Added
- **Human-in-the-loop pause/resume** — `RecoveryAction.SUSPEND(message, metadata)` pauses a run instead of raising. The agent serializes a `SuspendedRun` to the `SuspensionStore` and raises `TriageSuspendedError(token, run)`. Call `agent.resume(token, action=RecoveryAction.RETRY())` (or `REPLAN`, `ABORT`, etc.) to restart from the exact suspension point. The token is single-use; the store deletes it on load.
- **`SuspensionStore` protocol** — `async save(run)` / `async load(token)` / `async delete(token)`. `InMemorySuspensionStore` is the default (not durable across restarts). Swap for a Redis-backed implementation in production.
- **`suspension_store=` on `Agent`** — accepts any `SuspensionStore` implementation; defaults to `InMemorySuspensionStore`. Copied by `clone()`.
- **`Agent.resume(token, *, action)`** — resumes a suspended run. Loads the `SuspendedRun`, deletes the token, executes the supplied action, then continues the recovery loop. Shares the same `circuit_breakers` auto-signaling and OTel span/metrics instrumentation as `run()`.
- `TriageSuspendedError`, `SuspendedRun`, `SuspensionStore`, `InMemorySuspensionStore` exported from `triage.__all__`.

### Fixed
- **HALF_OPEN single-probe guarantee** — `CircuitBreaker.allow_request()` now sets `_probe_in_flight = True` atomically in HALF_OPEN. Concurrent callers receive `False` until the probe records its outcome via `record_failure()` or `record_success()`. All three clearing paths (`record_failure`, `record_success`, `reset`) clear the flag.
- **`circuit_breaker()` HALF_OPEN semantics** — `record_failure()` is now called *after* the inner strategy returns, not before. This preserves correct probe semantics: the failure is counted, but the inner strategy runs its full logic before the breaker re-opens.
- **`on_escalate`, `circuit_breakers`, OTel metrics** — added in this release cycle (see below).

### Added (same release cycle, shipping together)
- **`on_escalate` hook** — `Agent(on_escalate=async def(ctx) -> RecoveryAction | None)`: called just before `TriageEscalationError` is raised; return an action to override, `None` to proceed with escalation.
- **`circuit_breakers=` on `Agent`** — list of `CircuitBreaker` instances; `record_success()` is called on all of them after a clean `run()` return, closing HALF_OPEN breakers automatically.
- **OTel metrics** — `triage/observability/metrics.py`: five instruments (`triage.runs`, `triage.failures`, `triage.recoveries`, `triage.run.duration`, `triage.recovery.attempts`). Same lazy-import and auto-detect pattern as OTel spans. Pass `Agent(meter=...)` to override.
- **ROADMAP.md** — published at the repo root.

---

## [0.16.0] - 2026-07-21

### Added
- **Circuit breaker** — new `triage/breaker.py`: `CircuitBreaker` with CLOSED → OPEN → HALF_OPEN states, a sliding failure-count window (`window_seconds`), and a cooldown period (`cooldown_seconds`). State is shared across runs (plain `threading.Lock`-guarded, not a `ContextVar` — deliberate, since cross-run state is the point). `record_failure()` and `record_success()` are injectable with a `_now` parameter for deterministic testing without real-clock dependency.
- **`circuit_breaker()` strategy** — new `triage/strategies/circuit_breaker.py`: `circuit_breaker(breaker, inner, open_action="escalate")` factory. When the breaker is OPEN, returns `ESCALATE` (or `ABORT` if `open_action="abort"`) immediately without calling the inner strategy. When CLOSED or HALF_OPEN, records the failure and delegates to the inner strategy. Composes with all existing strategies — no new `RecoveryAction` kinds needed.
- `CircuitBreaker`, `BreakerState` added to `triage.__all__`.

### Fixed
- **GitHub Release notes** — `release.yml` now extracts the relevant `CHANGELOG.md` section for the tagged version and uses it as the release body, instead of a static "See CHANGELOG.md" placeholder.

---

## [0.15.1] - 2026-07-21

### Fixed
- Patch release to validate the automated release pipeline (autotag → release → PyPI publish). No functional changes from 0.15.0.

---

## [0.15.0] - 2026-07-21

### Added
- **Cost/token budgets** — new `triage/usage.py`: `Usage` dataclass (`input_tokens`, `output_tokens`, `cost_usd`, `calls`) and a thread-safe `UsageMeter`. `Agent.__init__` gains `max_tokens: int | None` and `max_cost_usd: float | None`; when exceeded, triage raises `TriageEscalationError` before the next recovery attempt (same pattern as `max_recovery_seconds`). Meter resets at the start of every `run()` and is isolated per concurrent run via `_RunState`.
- **`record_usage` injection** — injected into the wrapped fn alongside `record_step`/`update_state`; `triage.get_usage_recorder()` provides the same callback via `ContextVar` for agents that avoid signature changes.
- **`LLMClassifier` auto-reports usage** — `_call_sync()` and `_call_async()` duck-type `.usage` on the API response and push token counts to the run meter automatically. Covers Anthropic (`input_tokens`/`output_tokens`) and OpenAI-compatible (`prompt_tokens`/`completion_tokens`) backends. Silently skipped for backends that don't expose `.usage`.
- **HybridClassifier accuracy benchmarks** — `examples/benchmark.py` gains `SEMANTIC_CASES` (3× `PLAN_INCOMPLETE` + 2× `CONTEXT_OVERFLOW`) and `--hybrid` flag. `print_summary` bug fixed (previously always re-ran `RulesClassifier` regardless of which classifier was under test). `docs/concepts/classifiers.md` updated with accuracy tables for `LLMClassifier` and `HybridClassifier`.
- `Usage`, `UsageMeter`, `get_usage_recorder` added to `triage.__all__`.

---

## [0.14.0] - 2026-07-16

### Added
- **OpenTelemetry spans** — new `triage/observability/otel.py` package. All OTel imports are lazy so the module is safe to import without `opentelemetry-sdk` installed. Three spans per `run()`: `triage.run` (root, carries `triage.run_id` + `triage.task`), `triage.classify` (per classification, carries `triage.failure_type`), `triage.dispatch` (per strategy dispatch, carries `triage.action_kind`, `triage.failure_type`, `triage.attempt`; escalate/abort set status = ERROR). `Agent.__init__` gains `tracer=None` — pass an explicit `Tracer` or let triage auto-detect a configured global provider. `clone()` copies the tracer. Spans are additive; the six existing structured log events are unchanged. Install with `pip install triage-agent[otel]`.
- `examples/policy_sequence.py` — demonstrates `FailurePolicy.sequence()` with two scenarios: EXTERNAL_FAULT (retry → replan) and LOOP_DETECTED (replan → rollback).
- `examples/otel_tracing.py` — demonstrates OTel auto-detect and explicit-tracer modes with an in-memory span exporter.

### Fixed
- **CI now installs the actual package** — `pip install -e ".[dev,langgraph,langchain,sqlite,redis]"` replaces the hand-listed dependency list. Adapter test files (`test_adapter_langgraph.py`, `test_adapter_langchain.py`) now run in CI instead of silently skipping.
- **Single version source of truth** — `pyproject.toml` now uses `dynamic = ["version"]`; hatchling reads the version exclusively from `triage/__init__.py`. The previously redundant static `version =` field is removed.
- **Ruff violations fixed** — 50 violations resolved: `B023` loop-variable capture in `bench.py` (real bug: `on_recovery` closure now binds `failure_types` via default arg), import modernisation (`UP035`, `UP037`), import ordering (`I001`), line-length (`E501`). `ruff check triage/` now passes with zero findings and is enforced in CI.
- CI gains a `lint` job (`ruff check triage/`) and a `package` job (`python -m build && twine check dist/*`).

---

## [0.13.0]

### Added
- **Run-scoped checkpoints** — `Checkpoint` gains `run_id: str | None = None`. `Agent.run()` generates a UUID per call; rollback calls `latest(run_id=...)` so each concurrent run rolls back only to its own checkpoints. All three stores implement scoped filtering; SQLite adds a migration guard. Closes the concurrent-rollback footgun documented since v0.10.
- **`FailurePolicy.sequence(*strategies)`** — steps through strategies in order across successive failures of the same type, derived from `ctx.attempt_history` (no external state needed, safe for concurrent runs). Escalates once all strategies are exhausted. Raises `ValueError` if called with no strategies.

### Changed
- `CheckpointStore.latest()` signature updated to `latest(run_id=None)` — `None` preserves the existing global-latest behavior.
- `known-limitations.md` cleaned up: removed three stale "planned for v0.4" entries that had shipped in v0.4.

---

## [0.12.0]

### Added
- **Fuzzy loop detection** — `RulesClassifier(loop_similarity_threshold=0.85)` matches steps whose `tool_input` JSON strings are *similar*, not just identical, via `difflib.SequenceMatcher` (no new dependency). Comparison is consecutive within the window. `tool_called` still must match exactly.

---

## [0.11.0]

### Added
- **`InMemoryCheckpointStore` concurrency-safe** — `save()`/`load()`/`latest()` now guard the internal dict with an `anyio.Lock`.
- **`LLMClassifier`/`HybridClassifier` retry on transient errors** — `max_retries` (default 1) and `retry_backoff_base` (default 0.5s) constructor params. Retries fire for HTTP 429/500/502/503/529 or exception class names `RateLimitError`/`APITimeoutError`/`APIConnectionError`/`InternalServerError`.
- **`HybridClassifier(max_llm_calls_per_run=N)`** — caps LLM calls within one `Agent.run()` call; reset at the start of each run via `reset_call_count()`.
- **`Trajectory.append()` warns on non-monotonic `Step.index`** — structured `non_monotonic_step_index` warning; does not raise.
- **`corrections.jsonl` rotation** — `record_correction(..., max_lines=10_000)` rotates the file once it exceeds the threshold.

---

## [0.10.0]

### Added
- **Concurrency-safe `Agent`** — per-run state moved onto `_RunState` held behind a `ContextVar`. Two concurrent `run()` calls on the same `Agent` instance get independent trajectory/state/checkpoint bookkeeping. `Agent.clone()` still exists for independent hooks or stores.
- **Native-async classification** — `LLMClassifier` and `HybridClassifier` gain optional `async def aclassify(trajectory, task)` using native async SDK clients. `Agent._run_loop` detects and awaits `aclassify` directly, skipping the `anyio.to_thread.run_sync()` hop.

---

## [0.9.0]

### Added
- **Per-framework error patterns** — `RulesClassifier(framework="openai"|"anthropic"|"langgraph")` activates supplemental SDK-specific patterns for WRONG_TOOL_CALLED, SCHEMA_MISMATCH, and EXTERNAL_FAULT. Unknown framework values are silently ignored.
- **Step risk scoring** — `RulesRiskScorer` scores each recorded step; `Agent(risk_scorer=..., risk_threshold=0.9)` raises `TriageAbortError` before executing a step at or above the threshold. `StepRiskScorer` protocol and `RiskScore` dataclass are the public extension points.

---

## [0.8.0]

### Added
- **`strict_idempotency=True`** — escalates instead of retrying when any `step.idempotent=False` is in the trajectory.
- **`max_recovery_seconds`** — wall-clock budget cap for the recovery process.
- **Structured event logs** — all `logger` calls now pass `extra={"triage_event": ...}` dicts for structured log routing.
- **`triage.feedback` module** — `Correction`, `record_correction()`, `load_corrections()`, `Agent.report_misclassification()`.
- **`RulesClassifier.fit(corrections_path)`** — reviews misclassification coverage from a corrections file.
- **`FailurePolicy.from_yaml(path)`** — loads policy from `.toml` (stdlib) or `.yaml`/`.yml` (optional pyyaml).
- **Bench baseline comparison** — `run_benchmark(baseline_fn=...)` runs a raw agent alongside the triage-wrapped one; `BenchReport.compare()` returns a side-by-side table.
- **Multi-agent context propagation** — `_run_loop` reuses a chained child's `failure_type` instead of re-classifying.

---

## [0.7.0]

### Changed
- **Taxonomy trimmed to 9 types** — `HALLUCINATED_STATE` and `GOAL_DRIFT` removed (indistinguishable from `CONSTRAINT_IGNORED` without a labeled corpus).
- **Adapters cut to 2** — `crewai` and `openai_agents` adapters removed; `langgraph` and `langchain` remain.

### Added
- **`Step.idempotent: bool = True`** — informational flag for strategies that need to reason about side effects.
- **`triage.bench`** — `run_benchmark()` eval harness with `BenchReport`.

---

## [0.6.0]

### Added
- **`TIMEOUT` failure type** — `FailureType.TIMEOUT = "timeout"`, detected by `RulesClassifier` via `_TIMEOUT_RE`.
- **Lifecycle hooks** — `on_step`, `on_failure`, `on_recovery` sync callbacks on `Agent.__init__`; hook exceptions are swallowed; hooks copied by `clone()`.

---

## [0.5.0]

### Added
- **`py.typed` marker** — PEP 561 compliance; mypy/pyright now type-check triage in strict mode.
- **`CancelledError` propagation** — `_run_loop` uses `except BaseException` with re-raise for non-`Exception` subclasses.
- **`triage.testing` module** — `make_step()`, `RecordingAgent`, `assert_classifies_as()` test utilities.

---

## [0.4.0]

### Added
- **`max_total_attempts`** — global cross-type attempt cap on `Agent.__init__`.
- **`Agent.clone()`** — fresh per-run state, independent hooks, shared policy/classifier/store.
- **`FailurePolicy.chain(primary, fallback, after_kinds)`** — two-strategy fall-through factory.
- **`contextvars` injection** — `triage.get_recorder()` and `triage.get_state_updater()`.
- **`TriageContext` dataclass** — typed recovery context injected as `_triage_context` alongside legacy scalar kwargs.
- **`RulesClassifier` improvements** — configurable `loop_window`, expanded tool/schema/fault patterns.

---

## [0.3.0]

### Added
- **Async `LLMClassifier`** — `classify()` runs via `anyio.to_thread.run_sync`; event loop never blocked.
- **Real agent state in checkpoints** — `update_state(dict)` injected alongside `record_step`; state persisted and restored as `_triage_state` on ROLLBACK.
- **`HybridClassifier`** — rules first, LLM only on UNKNOWN.
- **BYOK env vars** — `TRIAGE_LLM_BASE_URL`, `TRIAGE_LLM_MODEL`, `TRIAGE_LLM_API_KEY`.
- **`attempt_history` on `FailureContext`** — `list[tuple[FailureType, str]]` of prior attempts.
