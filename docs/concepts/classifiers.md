# Classifiers

A classifier answers one question: **given a trajectory and a task, which `FailureType` best describes what went wrong?**

triage ships three classifiers. They all satisfy the same `Classifier` protocol, so you can swap them in `Agent.__init__` without touching anything else.

## The Classifier protocol

```python
class Classifier(Protocol):
    def classify(self, trajectory: Trajectory, task: str) -> FailureType: ...
```

`classify()` is **synchronous** — it must not be `async def`. triage runs it via `anyio.to_thread.run_sync()` inside the async recovery loop, keeping the event loop unblocked even for classifiers that make a blocking HTTP call.

### Optional: aclassify() for native-async classification

Classifiers that talk to an LLM API may additionally define:

```python
async def aclassify(self, trajectory: Trajectory, task: str) -> FailureType: ...
```

This is not part of the `Classifier` protocol itself — it's duck-typed. When present, `agent.py` awaits it directly instead of dispatching `classify()` to a thread, skipping that hop entirely. `LLMClassifier` and `HybridClassifier` both define `aclassify()` using the native async Anthropic/OpenAI client; `RulesClassifier` has no I/O and doesn't need one. You get this automatically — no configuration required, just use `LLMClassifier`/`HybridClassifier` as your `classifier=`.

### Optional: classify_with_confidence() for confidence-gated fallback

A classifier may also define `classify_with_confidence(trajectory, task) -> ClassificationResult` (and `aclassify_with_confidence`), returning a failure type *plus* a 0.0-1.0 confidence score instead of a bare `FailureType`. Also duck-typed, not part of the protocol. `LLMClassifier` defines both; `HybridClassifier(confidence_threshold=...)` is the primary consumer — see "Confidence scoring via classify_with_confidence()" and "Confidence-gated fallback" below for the full contract and why this exists.

---

## RulesClassifier

The default. Pattern-based, zero API calls, completes in microseconds.

```python
from triage.classifier.rules import RulesClassifier

clf = RulesClassifier()
clf = RulesClassifier(constraints=["do not use SQL", "output must be JSON"])
```

### Rules (evaluated in priority order)

| Priority | Failure type | Condition |
|---|---|---|
| 1 | `LOOP_DETECTED` | Last 3 steps share identical `tool_called` + canonical `tool_input` |
| 2 | `WRONG_TOOL_CALLED` | Any step's `error` matches `tool.{0,30}not found\|no tool named` |
| 3 | `SCHEMA_MISMATCH` | Any step's `error` matches `validation error\|json.*parse\|jsondecodeerror` |
| 4 | `EXTERNAL_FAULT` | Any step's `error` contains `"429"`, `"500"`, `"502"`, or `"503"` |
| 5 | `CONSTRAINT_IGNORED` | Any step's `llm_output` contains a string from `self.constraints` |
| 6 | `UNKNOWN` | No rule matched |

First match wins. If you need `CONSTRAINT_IGNORED` detection, pass constraint strings when constructing:

```python
clf = RulesClassifier(constraints=[
    "do not hallucinate",
    "must cite sources",
])
```

### Configuring the loop window

The default loop window is 3 steps. If your agent legitimately repeats the same tool call twice in a row (e.g. polling), raise the threshold:

```python
clf = RulesClassifier(loop_window=5)
```

A loop is only declared when `loop_window` consecutive steps share **both** the same `tool_called` **and** the same canonical `tool_input`. Steps with `tool_called=None` are never matched.

### Fuzzy loop detection

By default, `tool_input` must match **exactly** across the window. Real agents often rework a query slightly on each retry — `{"q": "revenue Q1"}` then `{"q": "revenue for Q1"}` — which the exact-match rule misses even though it's still a loop. Set `loop_similarity_threshold` (in `(0.0, 1.0]`) to catch these:

```python
clf = RulesClassifier(loop_similarity_threshold=0.9)
```

Similarity is computed with `difflib.SequenceMatcher.ratio()` on the canonical JSON string form of `tool_input`, comparing each step **against the previous step** in the window (not all steps against the first) — so a query that drifts gradually across the window is still caught, even if the first and last steps have drifted far apart from each other. `tool_called` must still match exactly across the whole window; only `tool_input` gets the fuzzy comparison.

Default is `None` — exact match only, unchanged from pre-v0.12 behavior. This is opt-in: existing code that doesn't pass `loop_similarity_threshold` sees no behavior change.

A threshold around `0.85`–`0.95` is a reasonable starting point; lower values risk false-positiving on genuinely different queries that happen to share a lot of characters (e.g. two searches with the same long boilerplate prefix).

### Structured error codes

Every rule above also checks a caller-supplied structured code in `Step.metadata`, in addition to its message-text pattern — a second, independent signal for the same failure type, not a separate rule. It's opt-in: nothing in `triage` populates `Step.metadata` automatically, so if you never set it, behavior is unchanged.

```python
async def my_agent(task: str, *, record_step, **kwargs) -> Any:
    try:
        result = await call_tool(...)
    except httpx.HTTPStatusError as e:
        record_step(Step(
            index=0, action="call_tool",
            error=str(e),
            metadata={"http_status": e.response.status_code},
        ))
        raise
```

Two keys are recognized:

| `metadata` key | Type | Source | Mapped `FailureType`s |
|---|---|---|---|
| `"http_status"` | `int` | `anthropic`/`openai` `APIStatusError.status_code`, `httpx.HTTPStatusError.response.status_code`, Ollama `ResponseError.status_code`, etc. | `429/500/502/503` → `EXTERNAL_FAULT`; `408/504` → `TIMEOUT` |
| `"json_rpc_code"` | `int` | An MCP `McpError`'s `error.code` (JSON-RPC 2.0) | `-32601` → `WRONG_TOOL_CALLED`; `-32700` → `SCHEMA_MISMATCH`; `-32603` → `EXTERNAL_FAULT` |

Only codes with an **unambiguous** single-`FailureType` mapping are matched. `404`/`400` HTTP statuses and JSON-RPC `-32602` ("Invalid params" — shared by both a bad tool name and a malformed argument shape) are deliberately excluded: a code that maps to more than one failure type would turn `RulesClassifier`'s zero-false-positive guarantee into a coin flip. An excluded or absent code simply falls through to the message-text rules, same as if `metadata` carried nothing at all.

`-32600` ("Invalid Request") is excluded too, despite the JSON-RPC spec describing it as an unambiguous "malformed request" code — corpus E (see `docs/known-limitations.md`'s "Corpus E scoping") found a real MCP server reusing it for a session/auth-lifecycle condition, not a malformed request. A code the spec defines cleanly and real servers use loosely is not safe to match on; only `-32700` (Parse error — can only mean the request body failed to parse as JSON) stayed in the `SCHEMA_MISMATCH` mapping.

For MCP, `mcp_error_metadata(exc)` does the extraction:

```python
from triage import Step, mcp_error_metadata

async def my_agent(task: str, *, record_step, **kwargs) -> Any:
    try:
        return await session.read_resource(uri)
    except Exception as exc:
        record_step(Step(
            index=0, action="read_resource",
            error=str(exc),
            metadata=mcp_error_metadata(exc),
        ))
        raise
```

It returns `{"json_rpc_code": code}` for an `McpError` (mcp 1.x) or `MCPError` (mcp 2.x), including one wrapped by `raise ... from` or inside an exception group, and `{}` for anything else or when it finds two different codes. It does not import `mcp`. You still have to record the step: if the callable raises without calling `record_step()`, the step `Agent` synthesizes has no metadata.

**Most MCP tool failures have no code to extract.** On a server built with the official Python SDK, a failed tool call — including an unknown tool name or bad arguments — returns an ordinary result with its error flag set (`isError` / `is_error`); nothing is raised. Check the flag and record the result text as `Step.error`; the message-text rules are then all that apply. In the same check, unknown resources, unknown prompts and client timeouts did raise, with codes `0`, `-32602`, `408` and `-32001` (they differ between 1.30.0 and 2.3.0). None of those is in the table above, so the code alone does not change their classification; a timeout is still caught by its message text. The mapping takes effect with servers that send `-32601`, `-32700` or `-32603`.

This exists to test whether a structural signal — a stable field or protocol code, rather than free-text SDK wording — generalizes across SDKs better than pattern tuning does. See `docs/known-limitations.md`'s "Corpus E scoping" section for the full rationale and what would still need to happen (a corpus built with real codes, and a per-framework extraction helper) before this changes measured accuracy on unfamiliar stacks.

### Accuracy on the synthetic suite

The benchmark in `examples/benchmark.py` runs trajectories covering all structurally-detectable failure types plus known negative cases (inputs that should **not** match). Results as of v0.14:

| Failure type | Cases | Pass | Notes |
|---|---|---|---|
| `LOOP_DETECTED` | 2 | 2 | Exact-match window = 3 |
| `WRONG_TOOL_CALLED` | 4 | 4 | OpenAI, Anthropic, generic patterns |
| `SCHEMA_MISMATCH` | 4 | 4 | JSONDecodeError, pydantic, invalid json |
| `EXTERNAL_FAULT` | 4 | 4 | 429, 500, 502, 503 |
| `CONSTRAINT_IGNORED` | 2 | 2 | With `constraints=` set |
| `UNKNOWN` (negatives) | 10 | 10 | No false positives |
| **Total** | **26** | **26** | **100%** |

These numbers reflect the synthetic test cases, not production data. Real-world accuracy depends on your framework's error message format, language, and SDK version. Run `python examples/benchmark.py` to test against the same suite locally, or add your own cases to the `CASES` list.

`PLAN_INCOMPLETE` and `CONTEXT_OVERFLOW` are intentionally absent from the table — they require semantic understanding and are never detected by `RulesClassifier` regardless of trajectory content.

### What RulesClassifier cannot detect

`PLAN_INCOMPLETE` and `CONTEXT_OVERFLOW` require semantic understanding of the trajectory. Pattern-matching physically cannot detect these. For these failure types, use `LLMClassifier` or `HybridClassifier`. If you use `RulesClassifier` alone and these failure types occur, they will be classified as `UNKNOWN` and routed to your `UNKNOWN` strategy (or escalated if none is set).

| Failure type | RulesClassifier | LLMClassifier / HybridClassifier |
|---|---|---|
| `WRONG_TOOL_CALLED` | ✓ | ✓ |
| `SCHEMA_MISMATCH` | ✓ | ✓ |
| `EXTERNAL_FAULT` | ✓ | ✓ |
| `TIMEOUT` | ✓ | ✓ |
| `LOOP_DETECTED` | ✓ | ✓ |
| `CONSTRAINT_IGNORED` | ✓ (with `constraints=`) | ✓ |
| `PLAN_INCOMPLETE` | ✗ → `UNKNOWN` | ✓ |
| `CONTEXT_OVERFLOW` | ✗ → `UNKNOWN` | ✓ |

---

## LLMClassifier

Semantic classifier that asks an LLM to read the trajectory and name the failure type.

```python
from triage.classifier.llm import LLMClassifier
```

### Open by default

`LLMClassifier` is entirely opt-in, and it isn't tied to any one vendor: triage's actual default classifier (`RulesClassifier`) already makes zero API calls to anyone, and when you do reach for `LLMClassifier`, Ollama — free, local, no account — works exactly the same way a paid backend does, via the same `base_url`/`TRIAGE_LLM_*` mechanism. `LLMClassifier()` never silently assumes a vendor for you: it always requires an explicit `model` (constructor arg or `TRIAGE_LLM_MODEL`) and raises `ValueError` listing all three options otherwise, so nothing here defaults you into a paid key without your say-so. The measurement scripts under `scripts/` (`llm_classifier_accuracy.py`, `hybrid_ambiguity_accuracy.py`, `mast_mode_pilot_accuracy.py`) follow the same principle at the CLI level: with nothing configured, they talk to a local Ollama server by default — an Anthropic key only gets used if you've actually set one.

### Installation

```bash
# OpenAI-compatible backend (Ollama, Groq, OpenAI, HuggingFace, etc.)
pip install openai

# Anthropic backend (Claude)
pip install "triage-agent[anthropic]"
```

### OpenAI-compatible backend

Pass `base_url` to use any OpenAI-compatible API — this is how Ollama, Groq, and OpenAI itself are all reached:

```python
# Ollama — local, no key needed
clf = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2")

# Groq
clf = LLMClassifier(
    base_url="https://api.groq.com/openai/v1",
    api_key="gsk_...",
    model="llama-3.1-8b-instant",
)

# Standard OpenAI
clf = LLMClassifier(
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
)
```

### Anthropic backend

Omit `base_url` to use Anthropic directly:

```python
clf = LLMClassifier(model="claude-haiku-4-5-20251001")  # reads ANTHROPIC_API_KEY from env

clf = LLMClassifier(
    api_key="sk-ant-...",
    model="claude-haiku-4-5-20251001",
    max_trajectory_steps=10,
)
```

### BYOK — environment variables

All parameters can be set via environment variables so you can switch providers without changing code:

| Variable | Purpose |
|---|---|
| `TRIAGE_LLM_BASE_URL` | Base URL for any OpenAI-compatible API |
| `TRIAGE_LLM_MODEL` | Model name override |
| `TRIAGE_LLM_API_KEY` | API key fallback |
| `TRIAGE_LLM_MAX_TOKENS` | Output token budget fallback (default 32 — see [Output budget and reasoning models](#output-budget-and-reasoning-models)) |

```bash
# Ollama — no config change needed
TRIAGE_LLM_BASE_URL=http://localhost:11434/v1 \
TRIAGE_LLM_MODEL=llama3.2 \
python agent.py
```

Explicit constructor arguments take precedence over environment variables.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `api_key` | `None` → env var | API key for the backend |
| `model` | `claude-haiku-4-5-20251001` (Anthropic) or `llama3.2` (OpenAI-compat) | Model name |
| `max_trajectory_steps` | `10` | How many recent steps to include in the prompt |
| `base_url` | `None` | If set, uses OpenAI-compatible backend |
| `max_retries` | `1` | Retries for transient errors before falling back to `UNKNOWN` |
| `retry_backoff_base` | `0.5` | Backoff seconds; doubles each retry (`0.5s`, `1s`, ...) |
| `max_tokens` | `32` (or `TRIAGE_LLM_MAX_TOKENS`) | Output token budget for the classification call |

### Multi-agent trajectories: `agent_id` in the prompt

Each step's prompt line includes `agent: <id>` when `Step.agent_id` is set, so a trajectory that interleaves steps from more than one agent doesn't look identical to a single-agent one. `None` (the default) omits the line — zero prompt change for existing single-agent callers. This is a prerequisite for, not itself an instance of, MAST-mode detection: `LLMClassifier` still only ever returns one of the 9 stable `FailureType` members — see `docs/concepts/multi-agent-failures.md`'s phase 3 scoping section for what a real MAST-mode classification prompt would need beyond this.

### Output budget and reasoning models

As of v1.2, `max_tokens` is configurable — previously hardcoded to `32`. That default is enough for a plain instruct model to emit one category word (`"external_fault"`), but a *reasoning* model (gpt-oss, o1/o3-style, DeepSeek-R1, Qwen3 "thinking" mode, ...) can spend the entire budget on hidden reasoning tokens before ever emitting the answer. The failure is silent and easy to misdiagnose: the API call succeeds, `finish_reason` comes back `"length"`, content is `""`, and `classify()` returns `UNKNOWN` — indistinguishable from a real auth or network failure unless you inspect the raw response yourself.

```python
clf = LLMClassifier(base_url="https://ollama.com/v1",
                    model="gpt-oss:120b-cloud", max_tokens=500)
```

Or via env var: `TRIAGE_LLM_MAX_TOKENS=500`. A few hundred tokens is usually enough headroom for a reasoning model's hidden thinking plus the final word. If you're not sure whether your model needs this, test it directly: a `finish_reason` of `"length"` with empty `content` on a plain "say ok" prompt at the default budget is the tell.

### Retrying transient errors

As of v0.11, both `classify()` and `aclassify()` retry on errors that look transient — HTTP `429`/`500`/`502`/`503`/`529`, or an exception class named `RateLimitError`, `APITimeoutError`, `APIConnectionError`, or `InternalServerError` (matched by name, not by importing the real SDK exception classes, so this works regardless of which backend you're on). Non-transient errors (bad request, auth failure, parse error) are never retried — they fall straight to `UNKNOWN` on the first attempt.

```python
clf = LLMClassifier(max_retries=2, retry_backoff_base=1.0)  # up to 3 attempts total
clf = LLMClassifier(max_retries=0)                          # disable retries entirely
```

Keep this budget small — classification runs on the failure path, and every retry adds latency on top of an agent that's already failing. The default (`max_retries=1`, `retry_backoff_base=0.5`) adds at most ~0.5s before falling back to `UNKNOWN`.

### Fallback behavior

`LLMClassifier` returns `FailureType.UNKNOWN` silently on any error — network failure, rate limit, parse error — once the retry budget (if any) is exhausted. This means a degraded LLM classifier degrades gracefully to your `UNKNOWN` strategy rather than crashing the recovery loop. Both `classify()` and `aclassify()` share this fallback and retry behavior.

### Confidence scoring via classify_with_confidence()

`classify_with_confidence(trajectory, task) -> ClassificationResult` (and its async counterpart `aclassify_with_confidence`) asks the model for both a category *and* a 0.0-1.0 confidence score, instead of just a category. It exists because a categorical answer alone gives a caller nothing to act on when the model is effectively guessing:

```python
from triage.classifier.base import ClassificationResult
from triage.classifier.llm import LLMClassifier

clf = LLMClassifier(base_url="https://ollama.com/v1", model="gpt-oss:120b", max_tokens=500)
result: ClassificationResult = clf.classify_with_confidence(trajectory, "task")
print(result.failure_type, result.confidence)
```

This was built in direct response to a measured negative result, not speculatively: `LLMClassifier`'s plain `_SYSTEM_PROMPT` was first changed to explicitly tell the model that `unknown` is a correct answer, not a fallback to avoid — re-measuring against `scripts/hybrid_ambiguity_accuracy.py` afterward found this made **no difference** (still a 100% override rate on genuinely out-of-taxonomy trajectories; see `docs/known-limitations.md`). Prompt wording alone didn't move this model off its bias toward a specific-sounding guess. A confidence score gives the caller (`HybridClassifier(confidence_threshold=...)`, most directly) a way to decline a low-confidence guess programmatically instead.

Parsing is deliberately conservative: the category must exactly match one of the nine `FailureType` values on the first non-empty response line (same strictness as `classify()`'s own parsing), and any unparseable or missing confidence number defaults to `0.0` — "couldn't read this" is treated the same as "don't trust this," so a threshold-gated caller declines safely rather than trusting a response it couldn't actually parse. On any API error, this returns `ClassificationResult(FailureType.UNKNOWN, 0.0)`, mirroring `classify()`'s fallback to `FailureType.UNKNOWN`.

**This model's self-reported confidence has not been independently validated as calibrated** — only as present and parseable. Calibrate any threshold you use against your own labeled data before trusting it in production; see `HybridClassifier`'s `confidence_threshold` below.

### Native async via aclassify()

`LLMClassifier` defines `async def aclassify(trajectory, task) -> FailureType`, backed by `AsyncAnthropic`/`AsyncOpenAI` instead of the sync client. `agent.py` detects and awaits this directly, avoiding the `anyio.to_thread.run_sync()` hop that `classify()` still needs. The sync and async clients are built and cached independently — calling both `classify()` and `aclassify()` on the same `LLMClassifier` instance creates one of each, not a shared client.

### Accuracy on the synthetic suite

`LLMClassifier` is tested against two case sets in `examples/benchmark.py`:

- `CASES` (26 cases) — the same structural suite as `RulesClassifier`
- `SEMANTIC_CASES` (5 cases) — `PLAN_INCOMPLETE` and `CONTEXT_OVERFLOW` trajectories that rules cannot detect

Run both at once:

```bash
ANTHROPIC_API_KEY=sk-ant-... python examples/benchmark.py --llm
```

Expected results on `claude-haiku-4-5-20251001` (structural + semantic, 31 cases total):

| Failure type | Cases | Notes |
|---|---|---|
| `LOOP_DETECTED` | 2 | Structural — LLM matches rules |
| `WRONG_TOOL_CALLED` | 4 | Structural — LLM matches rules |
| `SCHEMA_MISMATCH` | 4 | Structural — LLM matches rules |
| `EXTERNAL_FAULT` | 4 | Structural — LLM matches rules |
| `CONSTRAINT_IGNORED` | 2 | Semantic — LLM reads llm_output |
| `PLAN_INCOMPLETE` | 3 | Semantic — LLM detects missing sub-goals |
| `CONTEXT_OVERFLOW` | 2 | Semantic — LLM detects forgotten context |
| `UNKNOWN` (negatives) | 10 | No false positives expected |

`PLAN_INCOMPLETE` and `CONTEXT_OVERFLOW` are the two types that meaningfully differentiate `LLMClassifier` from `RulesClassifier`. These cases are intentionally designed with clear semantic signals (task stated two goals, agent reported only one; constraint stated at step 0, violated at the last step) to reflect the category accurately. The LLM may still return `UNKNOWN` on edge cases — use `HybridClassifier` in production to bound API cost while covering these types.

---

## HybridClassifier

Runs `RulesClassifier` first. Only calls the LLM when rules return `UNKNOWN`.

```python
from triage.classifier.hybrid import HybridClassifier
from triage.classifier.llm import LLMClassifier

classifier = HybridClassifier(llm=LLMClassifier())
```

`HybridClassifier` also defines `aclassify()`: it runs `RulesClassifier` synchronously (as before), and on `UNKNOWN` calls `self._llm.aclassify()` if the wrapped LLM classifier defines one — falling back to `self._llm.classify()` otherwise. No extra config needed; passing `HybridClassifier(llm=LLMClassifier())` as `classifier=` gets the async path automatically.

This is the recommended production configuration:

- Rules handle the common cases (loops, HTTP errors, schema failures) for free
- LLM handles the semantically ambiguous cases (`CONTEXT_OVERFLOW`, `PLAN_INCOMPLETE`)
- LLM is only called when necessary — API cost stays low

### Capping LLM calls per run

An agent that keeps failing ambiguously within one `Agent.run()` call — retry, fail, retry, fail — will call the LLM once per recovery attempt by default. `max_llm_calls_per_run` caps that:

```python
classifier = HybridClassifier(llm=LLMClassifier(), max_llm_calls_per_run=2)
```

Once the cap is hit, `HybridClassifier` returns `UNKNOWN` for any further rules-ambiguous failure in that run, without calling the LLM. `Agent.run()` resets the counter (via `reset_call_count()`, duck-typed — checked with `getattr`) at the start of every run, so the budget applies per run, not per classifier lifetime.

If you share one `HybridClassifier` instance across multiple agents or concurrent `run()` calls, the reset is best-effort rather than strictly isolated per task — a concurrent run's reset can zero out a budget another run was still counting against. Note that `agent.clone()` shares the *same* classifier instance as the original, so it does not give you an independent budget either. Construct a separate `HybridClassifier(llm=...)` per concurrent task if you need a precise, independent budget per task.

```python
agent = triage.Agent(
    my_agent,
    policy=policy,
    classifier=HybridClassifier(llm=LLMClassifier()),
)
```

### Confidence-gated fallback (confidence_threshold)

By default, `HybridClassifier` trusts *any* non-`UNKNOWN` answer the LLM fallback returns — this measurably overturns a correct, conservative rules `UNKNOWN` into a confident wrong guess (see `docs/known-limitations.md`'s "close the recall gap, but not the precision gap" section: a 100% override rate on genuinely out-of-taxonomy trajectories in one real measurement). `confidence_threshold` fixes this by gating the fallback on `LLMClassifier.classify_with_confidence()` instead of `classify()`:

```python
classifier = HybridClassifier(llm=LLMClassifier(), confidence_threshold=0.7)
```

`confidence_threshold=None` (the default) is the original, unconditional behavior — **every existing caller's behavior is unchanged unless you explicitly set this.** When set, a rules-`UNKNOWN` escalates to `classify_with_confidence()` (or `aclassify_with_confidence()` on the async path); the result is only trusted if its confidence is `>= confidence_threshold`, otherwise `HybridClassifier` returns `UNKNOWN` — same as if the LLM fallback had said `UNKNOWN` itself. If the wrapped classifier doesn't define a `*_with_confidence` method (e.g. a custom `Classifier` implementation without one), setting `confidence_threshold` is a silent no-op, not an error — it falls back to the unconditional `classify()`/`aclassify()` path.

**Pick a threshold by measuring, not guessing.** `LLMClassifier`'s self-reported confidence has not been independently validated as calibrated for your traffic. `scripts/hybrid_ambiguity_accuracy.py --confidence-threshold FLOAT` scores the override-rate/recall tradeoff at a given threshold against the ambiguous corpus — try a few values and compare against the `--confidence-threshold`-unset baseline before choosing one:

```bash
PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py --confidence-threshold 0.7
```

Separate runs mix the threshold's effect with run-to-run noise, so to choose a value use `--sweep`: it calls the model once per entry, scores every threshold against those same answers using training data only (corpora A, B, C and the ambiguous corpus), and suggests one. Then score that single value on held-out corpora D and E, once:

```bash
PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py --sweep --repeats 3 --out sweep.json
PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py --score-holdout \
    --confidence-threshold <chosen> --out holdout.json
```

No value is recommended. Measured with `openai/gpt-oss-120b` on Groq, a threshold of 0.9 cost more correct recoveries on held-out data than the wrong answers it removed — see [Known limitations](../known-limitations.md).

#### Recalibrating from your own corrections

The repository's corpora are not your traffic. `calibrate_threshold()` scores thresholds against the failures you saved with `agent.report_misclassification()` or `record_correction()`:

```python
from triage import calibrate_threshold

llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2")
report = await calibrate_threshold(llm, "corrections.jsonl")

if report.threshold is None:
    print(report.reason)
else:
    for row in report.rows:
        print(row.threshold, f"{row.kept}/{row.n_unknown}", f"{row.recovered}/{row.n_answerable}")
    print("suggested:", report.threshold)
```

It calls your classifier once per saved failure that `RulesClassifier` leaves `UNKNOWN`, and suggests a value. It never applies it: pass it to `HybridClassifier(confidence_threshold=...)` yourself. Read before trusting the result:

- **Record correct answers too.** A file that holds only mistakes understates how often the model is right and pushes the threshold up.
- **Label out-of-taxonomy failures `FailureType.UNKNOWN`.** At least 10 scored failures labeled `unknown` and 10 labeled otherwise are needed (`min_per_group=`). That floor guards against noise; it does not make the result significant.
- **The numbers are in-sample.** They are measured on the data the threshold was chosen from.
- **Older entries are skipped.** Entries written by earlier versions lack the inputs needed to classify them again (`report.n_legacy`).
- **A path does not include the rotated file.** Pass `load_corrections(path + ".1") + load_corrections(path)` to use both.

### Accuracy on the synthetic suite

`HybridClassifier` is tested against the same `CASES + SEMANTIC_CASES` (31 cases) as `LLMClassifier`:

```bash
ANTHROPIC_API_KEY=sk-ant-... python examples/benchmark.py --hybrid
```

Because `HybridClassifier` runs `RulesClassifier` first and only calls the LLM on `UNKNOWN`, it should match `RulesClassifier` exactly on the 26 structural cases (zero API calls) and match `LLMClassifier` on the 5 semantic cases (one LLM call each). The LLM call budget for the benchmark is unlimited by default — pass `max_llm_calls_per_run=N` to `HybridClassifier` if you want to measure the effect of capping it.

Run both classifiers together to compare side by side:

```bash
ANTHROPIC_API_KEY=sk-ant-... python examples/benchmark.py --llm --hybrid
```

---

## SystemOneClassifier

A semantic classifier backed by a "System One" decision model. Instead of free text to parse,
the model returns one of the nine failure types with a probability for it.

```python
from triage.classifier.hybrid import HybridClassifier
from triage.classifier.systemone import SystemOneClassifier

# Laya: open, local, no account or key
#   pip install "laya[serve]" && laya-serve
clf = SystemOneClassifier(base_url="http://localhost:8000")

# TypeSafe's hosted Jev: reads TYPESAFE_API_KEY
clf = SystemOneClassifier()

agent = triage.Agent(my_agent, policy=policy, classifier=HybridClassifier(llm=clf))
```

No extra is needed. Any request or response error resolves to `unknown` and is logged as
`systemone_failed`.

!!! warning "Measured on hosted Jev: negative result"
    On the training corpora, hosted Jev overrode 54 of 57 true unknowns, and no
    `confidence_threshold` fixed that without losing recoveries (best score 0.656, still 25 of 57
    overridden). No threshold is recommended. Local Laya has not been measured. See
    [Known limitations](../known-limitations.md). `scripts/hybrid_ambiguity_accuracy.py
    --systemone --sweep` scores every threshold on your own setup.

**What is sent.** The task and the most recent steps, newest first: error, exception type,
action, agent id, tool name and model output, each truncated. `tool_input` and `tool_output`
are not sent. With hosted Jev this data leaves your machine.

**Small context windows.** Laya's checkpoints read as little as 512 tokens and drop the end of
longer input, so in practice only the newest few steps may be read.

**Confidence.** `classify_with_confidence()` reports the probability of the chosen option
(Laya's `answer_confidence` when present), not the response's `confidence` field, which the two
servers define differently. A threshold chosen for `LLMClassifier` or for one model does not
carry over to another.

| Setting | Argument | Environment variable | Default |
|---|---|---|---|
| Server | `base_url` | `TRIAGE_SYSTEMONE_BASE_URL` | hosted Jev |
| Model | `model` | `TRIAGE_SYSTEMONE_MODEL` | `jev-latest` hosted; omitted otherwise |
| Key | `api_key` | `TYPESAFE_API_KEY` (hosted only) | none |

`TYPESAFE_API_KEY` is never sent to a custom `base_url`. If your `laya-serve` sets
`LAYA_API_KEY`, pass the same value as `api_key=`.

**Cost.** Hosted Jev calls count toward `max_cost_usd` at $0.042 per million input tokens
(output is free; TypeSafe's published rate, checked 2026-12-14). The model named in the
response is the one priced, so local Laya costs nothing even if you request a Jev model id.
For a gateway or a negotiated rate, add your model ID to `triage.pricing.PRICE_TABLE`.

---

## Choosing a classifier

| Classifier | Cost | Types covered | Use when |
|---|---|---|---|
| `RulesClassifier` | Free | 7 of 9 (structural only) | Default; production with mostly structural failures |
| `LLMClassifier` | API call on every failure | All 9 | Agents with complex reasoning failures |
| `HybridClassifier` | API call only for `UNKNOWN` | All 9 | Most production agents — best cost/coverage tradeoff |
| `SystemOneClassifier` | Free with local Laya; per token with Jev | All 9 | Trying a decision model; no threshold recommended |

`RulesClassifier` cannot detect `PLAN_INCOMPLETE` or `CONTEXT_OVERFLOW` — these always return `UNKNOWN`. If your agents produce these failure types, use `LLMClassifier` or `HybridClassifier`. Run `python examples/benchmark.py --hybrid` to measure accuracy on the synthetic suite (including semantic cases) before deploying.

---

## Writing a custom classifier

Any object with a synchronous `classify(trajectory, task) -> FailureType` method satisfies the protocol:

```python
from triage.taxonomy import FailureType
from triage.trajectory import Trajectory

class MyClassifier:
    def classify(self, trajectory: Trajectory, task: str) -> FailureType:
        # inspect trajectory.steps, task, return a FailureType
        if any("budget exceeded" in (s.error or "") for s in trajectory.steps):
            return FailureType.CONSTRAINT_IGNORED
        return FailureType.UNKNOWN

agent = triage.Agent(my_agent, policy=policy, classifier=MyClassifier())
```

If your custom classifier makes an async API call, add an optional `aclassify()` method — `agent.py` will detect and await it directly instead of running `classify()` in a thread:

```python
class MyAsyncClassifier:
    def classify(self, trajectory: Trajectory, task: str) -> FailureType:
        ...  # sync fallback path, e.g. anyio.from_thread or a blocking client

    async def aclassify(self, trajectory: Trajectory, task: str) -> FailureType:
        # inspect trajectory.steps, task, await your async client, return a FailureType
        ...
```

To make your custom classifier usable with `HybridClassifier(confidence_threshold=...)`, add an optional `classify_with_confidence()` method (and/or `aclassify_with_confidence()`) returning a `ClassificationResult`:

```python
from triage.classifier.base import ClassificationResult

class MyConfidentClassifier:
    def classify(self, trajectory: Trajectory, task: str) -> FailureType:
        ...  # required — the plain fallback path

    def classify_with_confidence(self, trajectory: Trajectory, task: str) -> ClassificationResult:
        # same inspection as classify(), plus a 0.0-1.0 confidence in the answer
        return ClassificationResult(failure_type=..., confidence=...)
```

Without this method, `confidence_threshold` on `HybridClassifier` is simply ignored for your classifier — not an error, just a no-op, since not every classifier has a meaningful confidence to report.
