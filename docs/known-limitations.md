# Known Limitations

This page documents the current limitations of triage honestly. Some are design tradeoffs, some are on the roadmap, and some are fundamental constraints of the approach.

---

## Classifier

### RulesClassifier cannot detect semantic failures

`RulesClassifier` is pattern-based and makes zero API calls. It reliably detects structural failures — wrong tool name, bad JSON, HTTP errors, loops — but it physically cannot detect:

- `PLAN_INCOMPLETE` — requires knowing what sub-goals were supposed to be completed
- `CONTEXT_OVERFLOW` — requires detecting that the agent lost track of earlier context

These types return `UNKNOWN` from `RulesClassifier`. If your agent produces them, either:

- Map `UNKNOWN` to an appropriate recovery strategy as a catch-all
- Use `HybridClassifier(llm=LLMClassifier())` to get semantic detection at low cost (LLM is only called when rules return `UNKNOWN`)

### LLMClassifier blocks the event loop ~100–400ms — unless you use aclassify()

`LLMClassifier.classify()` is synchronous — required by the `Classifier` protocol (see `core.md` Rule 5) — so triage runs it via `anyio.to_thread.run_sync()` on the failure path, adding ~100–400ms of thread-hop latency.

As of v0.10, `LLMClassifier` (and `HybridClassifier`, when wrapping one) also defines `async def aclassify(trajectory, task)`, using the native async Anthropic/OpenAI client. `agent.py` detects `aclassify` via `getattr` and awaits it directly instead of dispatching to a thread — no protocol change required, since most classifiers (e.g. `RulesClassifier`) have no I/O and don't need it. This is automatic: pass `LLMClassifier()` or `HybridClassifier(llm=LLMClassifier())` to `Agent(classifier=...)` and the async path is used whenever available.

### Accuracy is corpus-dependent

`RulesClassifier` scores 100% on the in-corpus synthetic suite in `examples/benchmark.py` (see `docs/concepts/classifiers.md` for the full table) — but that suite is training data, so the number says nothing about generalization.

The honest figure is the held-out one, and it currently comes from corpus D, not corpus C.
Corpus C (27 entries from azure-core, Mistral, Cohere, Groq, LiteLLM, Vertex AI, and
LlamaIndex) was genuinely held-out through v1.0 — scored once, **52% recall at 100%
precision**. The v1.1 release then tuned `rules.py` directly against corpus C's 13 misses,
which converts a corpus to training data (the same thing that happened to corpus A in v0.25
and corpus B in v0.26) — corpus C now scores 100% and that number is no longer evidence of
generalization. Corpus D (20 entries from `huggingface_hub`, Ollama, OpenRouter, the Model
Context Protocol, CrewAI, Semantic Kernel, and novel phrasings) replaced it, scored once
immediately after the v1.1 tuning pass: **40% recall at 100% precision**.

### The v1.1 tuning pass did not generalize — read recall per type, and across corpora

This is the most important limitation on this page. Held-out recall splits into two groups
that point in opposite directions, and the split has to be read across both corpora to see
what actually happened:

| Failure type | Corpus C pre-tuning (v1.0) | Corpus D post-tuning (v1.1) | Does classification change the outcome? |
|---|---|---|---|
| `external_fault` | 8/9 — 89% | 3/4 — 75% | No — any retry heals it |
| `timeout` | 4/5 — 80% | 3/3 — 100% | No — any retry heals it |
| `schema_mismatch` | 1/6 — 17% | 1/4 — 25% | Yes — recovery needs the schema hint |
| `wrong_tool_called` | 0/6 — 0% | 0/8 — 0% | Yes — recovery needs the manifest hint |
| **Self-healing types** | **12/14 — 86%** | **6/7 — 86%** | classification buys nothing over blind retry |
| **Routing-sensitive types** | **1/12 — 8%** | **1/12 — 8%** | classification is the entire value proposition |

`external_fault` and `timeout` are self-healing: a bare `for attempt in range(3)` loop recovers
them without knowing anything about the failure. triage classifying them correctly is real, but
it is not worth a dependency, and — as the identical 86% on both corpora shows — it's also easy
to sustain, because that group clusters around a small, largely SDK-independent vocabulary (HTTP
status codes, the words "timeout" and "rate limit"). `wrong_tool_called` and `schema_mismatch`
are the types where routing a *typed* hint to a *matched* strategy beats blind retry, and where
`RulesClassifier` actually needs to work — the routing-sensitive column shows it detects 1 of 12
on both corpora, before and after an entire tuning cycle aimed directly at improving it.

**Why the tuning pass didn't move the number.** v1.1 added roughly 15 new regex alternatives
and two exception-type entries, all reverse-engineered from corpus C's 13 exact miss strings
(e.g. `"tool with name 'x' was not found in the provided tool definitions"`, an Azure
resource-path shape). Every one of corpus C's misses became a hit. None of that transferred:
Ollama phrases a missing model as `"model 'x' not found, try pulling it first"`; MCP servers
say `"Unknown tool: x"` or the completely generic `"Method not found"`; Semantic Kernel says
`"Function 'x' not found in any plugin."`; CrewAI says `"Action 'x' don't exist"`. Four
different vendors, four unrelated ways to say the same failure, none matching a pattern tuned
on a fifth vendor's wording. This is not a bug in the specific patterns added — it's a property
of the approach: **literal string/regex tuning against one held-out corpus's misses does not
generalize to a different corpus of the same failure types**, because SDK vendors do not share
a vocabulary for "no such tool" or "malformed request" the way they share HTTP status codes.

One precision defect did surface during the corpus D pass and was fixed on the spot (not left
for a future cycle, and not counted as "using D as training data" — it is a bug fix, not a
recall improvement): the v1.1 patterns had added `OutputParserError` as a blanket
exception-type match for LlamaIndex's schema-parsing failures, and corpus D found CrewAI raises
an unrelated exception with the identical class name for an unrecognized action. That fallback
was replaced with a message pattern specific to LlamaIndex's actual wording. Corpus D's
precision is 100% as a result — the general risk this illustrates is worth restating: an
exception *class name* is not a stable cross-SDK identity, and a blanket match on one is exactly
as fragile as the string patterns above, just less visible until a second framework reuses the
name for something else.

The synthetic routing demo in the README shows triage beating a no-recovery baseline only on
the routing-sensitive types. Both that number and this one are honest; together they say the
core claim is demonstrated in principle and, after one tuning cycle aimed squarely at closing
the gap, still not delivered on error formats `rules.py` hasn't specifically seen.

**Practical implication.** If your stack's error strings resemble the ones in `rules.py`
(OpenAI, Anthropic, LangChain, botocore, azure-core, Mistral, Cohere, Groq, LiteLLM, Vertex AI,
LlamaIndex), routing works. If not — and corpus D suggests most stacks won't — expect most tool
and schema failures to return `UNKNOWN` and fall through to `default`: safe, but no better than
the retry loop you would have written yourself. `LLMClassifier`/`HybridClassifier` generalize
across wording by construction (they read the meaning, not a literal string) — measured against
corpus D with a real model (below), not just asserted — so for routing-sensitive types on any
stack not in the list above, prefer them over `RulesClassifier` alone rather than waiting on
further pattern tuning. Other mitigations: pass `framework=` for the three SDKs it supports, or
supply a custom classifier for your stack's specific wording.

### LLMClassifier/HybridClassifier close the recall gap, but not the precision gap

Corpus D scored with `HybridClassifier(llm=LLMClassifier(model="gpt-oss:120b-cloud"))`
(Ollama Cloud, a real reasoning model; reproduce with `scripts/llm_classifier_accuracy.py`):

| Classifier | Routing-sensitive recall | Misroutes (of 20) |
|---|---|---|
| `RulesClassifier` | 1/12 — 8% | 0 |
| `LLMClassifier` alone | 9–10/12 — 75–83% (two runs) | 4/20 — 20% |
| `HybridClassifier` | 10/12 — 83% | 3/20 — 15% |

The recall claim above is now backed by data, not just architecture: 8% → 83%. It costs
`RulesClassifier`'s 100%-precision guarantee, though — every rules miss falls to safe
`UNKNOWN` by construction; `HybridClassifier` misrouted 3 of 20 entries in this run.

One of those is a structural risk worth naming, not just LLM noise. `HybridClassifier.classify()`
is exactly:

```python
result = self._rules.classify(trajectory, task)
if result is not FailureType.UNKNOWN:
    return result
return self._llm.classify(trajectory, task)   # (simplified — see triage/classifier/hybrid.py)
```

It cannot distinguish *why* rules returned `UNKNOWN` — "this wording isn't recognized but
there's a real answer" and "this genuinely has no answer" look identical to that `if`. Corpus
D's one entry with true label `unknown` (a permission-denied string with no discriminating
keyword) was correctly left as `UNKNOWN` by `RulesClassifier` — the safe, correct answer —
and `HybridClassifier` overturned it into a confident wrong guess anyway, in every LLM-involving
run in this measurement. The other 2 misroutes were both in `wrong_tool_called`, at a consistent
6/8 across runs — not every tool-not-found phrasing reads unambiguously even to a model that
understands meaning.

**This mechanism is now a measured rate, not just `n=1`.** `scripts/hybrid_ambiguity_accuracy.py`
scores `tests/data/error_corpus_ambiguous.json` (16 entries) specifically to answer "how often":

| Group | Result |
|---|---|
| `unknown_labeled` (12 entries, true label `unknown`) — override rate | **12/12 = 100%** |
| `tricky_but_classifiable` (4 entries, real label, obliquely phrased) — recall | 4/4 = 100% |

Run against `gpt-oss:120b` (Ollama Cloud). Every single genuinely-unknown entry was overturned
into a confident wrong guess — the corpus D `n=1` wasn't an outlier, it was the whole
distribution. The wrong guesses cluster hard on one label: **all 12 of 12** overrides came back
`external_fault` — the model appears to default to "external fault" as its catch-all answer for
account-suspended / quota-exceeded / policy-blocked wording it can't otherwise place, rather
than recognizing "I don't actually know" as a valid answer. (Corrected from an earlier version
of this doc, which misreported this breakdown as 11/12 — that number actually belongs to the
*post-fix* re-measurement below, and got attached to the wrong run.) The other half of the same
run is the reason `HybridClassifier` exists at all: all 4 `tricky_but_classifiable` entries (real
failures phrased obliquely enough that `RulesClassifier` also misses them) were correctly
recovered — the recall gap really does close, at the same time the precision gap is this wide.

**Tried a prompt fix, re-measured, it didn't work.** `triage/classifier/llm.py`'s `_SYSTEM_PROMPT`
was changed to explicitly tell the model that `unknown` is a correct answer, not a fallback to
avoid, when the trajectory doesn't clearly support another category (see the comment above
`_SYSTEM_PROMPT` in that file). Re-running `hybrid_ambiguity_accuracy.py` and
`llm_classifier_accuracy.py` against the same corpora, same model, afterward:

| Measurement | Before | After |
|---|---|---|
| `unknown_labeled` override rate | 12/12 = 100% | 12/12 = 100% — unchanged |
| `tricky_but_classifiable` recall | 4/4 = 100% | 4/4 = 100% — unchanged |
| Corpus D routing-sensitive recall | 10/12 = 83% | 10/12 = 83% — unchanged |

The override rate did not move. One entry's specific wrong guess shifted — the EU-data-residency
entry moved from `external_fault` to `constraint_ignored` — but that's a lateral change between
two wrong answers, not progress toward the correct one (`unknown`). No regression either: recall
on both the ambiguous corpus and corpus D held exactly steady. **Conclusion: telling this model
in the system prompt that "unknown" is an acceptable answer does not change its behavior in any
measurable way.** This reads as a real behavioral bias (toward a specific-sounding answer over
admitted uncertainty), not a missing-instruction problem — the same class of finding as MAST
phase 2's negative result elsewhere in this project, arrived at the same way: try the cheap fix,
measure it honestly, report a negative result as a complete answer rather than iterate on wording
indefinitely. The path forward is a confidence signal the caller can act on programmatically
(gate `HybridClassifier`'s fallback on it) rather than a categorical answer alone — see
`ROADMAP.md`'s SystemOneClassifier section.

Results vary run to run (reasoning-model sampling) — this is a representative measurement,
not a frozen benchmark the way `RulesClassifier`'s corpus D floor is; there's no CI-enforced
floor for it, and there shouldn't be one without a fixed model and fixed sampling — the
`unknown_labeled` sample is 12 now, not corpus D's single entry, but this is still one run.
If you adopt `HybridClassifier` for routing-sensitive types, plan for occasional confident
misroutes, not just occasional `UNKNOWN`s — especially wherever a genuinely-ambiguous failure
is plausible in your traffic. At a 100% override rate on this run, "occasional" undersells it:
treat any `HybridClassifier` answer on a trajectory that might be genuinely out-of-taxonomy as
guilty until proven innocent, not as a safe default.

**What this means for where effort goes next.** Another round of "generate corpus E, tune
`rules.py` against D's misses, score E" would very likely repeat this exact result — the
approach, not the pattern set, is the ceiling. Closing the routing-sensitive gap for
`RulesClassifier` probably needs a structural change (broader signal than literal message
patterns — e.g. deriving matches from a smaller number of stable field names or error-code
enums that SDKs *do* share, rather than free-text message wording) rather than another
tuning cycle. Corpus E should be generated either to test such a structural approach, or to
confirm this finding is not an artifact of corpus D's particular source mix before committing
to that redesign.

### A confidence threshold does not close the precision gap either

Measured 2026-12-11 with `openai/gpt-oss-120b` on Groq (`--max-tokens 500`), using
`scripts/hybrid_ambiguity_accuracy.py`.

**Training data** (`--sweep --repeats 3`: corpora A, B, C and the ambiguous corpus; 23 entries
reached the model, 3 calls each; no malformed confidence replies):

| Threshold | True unknowns overridden | Answerable failures recovered | Score |
|---|---|---|---|
| none | 55/57 | 12/12 | not scored |
| 0.9 | 41/57 | 12/12 | 0.640 |
| 0.965 (script's suggestion) | 7/57 | 5/12 | 0.647 |

Refusing every answer scores 0.5, so no threshold does much better than that. 0.965 was
rejected: it only holds between 0.96 and 0.97 and loses more than half the recoveries. 0.9 was
the highest tabulated value that lost none, and was the one value taken to held-out data.

**Held out** (`--score-holdout --confidence-threshold 0.9`, run once):

| Corpus | Configuration | Self-healing | Routing-sensitive | Unknown kept | Precision |
|---|---|---|---|---|---|
| D | rules only | 6/7 | 1/12 | 1/1 | 7/7 |
| D | hybrid, no threshold | 7/7 | 10/12 | 0/1 | 17/20 |
| D | hybrid, 0.9 | 7/7 | 8/12 | 0/1 | 15/18 |
| E | rules only | 6/6 | 4/9 | 1/1 | 10/10 |
| E | hybrid, no threshold | 6/6 | 7/9 | 0/1 | 13/16 |
| E | hybrid, 0.9 | 6/6 | 6/9 | 0/1 | 12/14 |

Across D and E the threshold cost 3 routing-sensitive recoveries (17/21 to 14/21), removed 1
wrong answer (6 to 5) and kept neither true unknown. **No threshold is recommended, and the
default stays `None`.** For this model, self-reported confidence does not separate right
answers from guesses well enough to gate on.

Limits of this result: one model on one provider; the 12 answerable training samples are 4
hand-written entries asked 3 times; D and E hold only 2 true unknowns between them; and the two
hybrid configurations use different prompts and separate calls, so a difference of one or two
entries may be sampling noise. D and E have now been used for this question, so do not try
another threshold against them.

### Hosted Jev's probabilities do not close it either

Measured 2026-12-13 by the repo owner, `jev-1.14.0` (alias `jev-latest`) through
`SystemOneClassifier`, `scripts/hybrid_ambiguity_accuracy.py --systemone --sweep --repeats 3`.
Training data only, the same 23 entries and 3 calls each as the table above (69 samples, no
malformed replies). The confidence gated on is the probability of the chosen option. The figures
below are copied from the printed output; the raw `systemone_sweep.json` stayed on the owner's
machine and is not committed. D and E were not scored.

| Threshold | True unknowns overridden | Answerable failures recovered | Score |
|---|---|---|---|
| none | 54/57 | 12/12 | not scored |
| 0.9 | 42/57 | 9/12 | 0.507 |
| 0.95 | 36/57 | 9/12 | 0.559 |
| 0.975 (script's suggestion) | 25/57 | 9/12 | 0.656 |
| 0.99 | 16/57 | 6/12 | 0.610 |
| 1.0 | 0/57 | 3/12 | 0.625 |

Refusing every answer scores 0.5. **No threshold is recommended.** Jev is confidently wrong on
true unknowns: ungated it overrides 54 of 57, against 55 of 57 for `gpt-oss-120b`, and at
0.9, the value used above, it overrides 42 of 57 and loses 3 of the 12 recoveries, where
`gpt-oss-120b` overrode 41 and lost none. The best score, 0.656, needs a threshold above 0.97
and still overrides 25 of 57 true unknowns (44%). No threshold above 0.58 recovers all
12 answerable samples, and the suggested 0.975 sits on a steep stretch (29/57 at 0.97, 16/57 at
0.99), so it would not be stable on new data.

Limits: 57 and 12 are 19 and 4 entries asked 3 times each, so the effective sample is 23
entries; the 3 repeats are not independent. One model version, one question wording, and
untuned option descriptions (`_CRITERIA` in `triage/classifier/systemone.py`), which could move
this either way. Local Laya has not been measured.

### Corpus E scoping: what a "structural signal" concretely looks like

The paragraph above says the next `rules.py` cycle needs a structural change, not more
pattern tuning. This section makes that concrete against corpus D's actual 11 routing-sensitive
misses, rather than leaving "structural" as an abstract goal.

**The precedent already in the codebase.** `rules.py`'s botocore handling
(`_BOTOCORE_RE` / `_BOTOCORE_CODE_MAP`) is already this pattern: botocore wraps every AWS
error in one uniform envelope — `"An error occurred (ErrorCode) when calling the
OperationName operation: ..."` — so one regex extracts `ErrorCode` and a small code→type
table (`Throttl` → `external_fault`, `NotFound` → `wrong_tool_called`, ...) covers every AWS
service without a service-specific pattern. It generalizes *within* botocore because the
envelope is stable across all of boto3's ~300 services. It says nothing about generalizing
*across* SDKs, because no other SDK shares that envelope — that's the ceiling the corpus D
result measured.

**Worked example: MCP JSON-RPC codes are the strongest candidate.** Corpus D's two MCP
entries were sourced from documented protocol codes — see the source comments in
`scripts/gen_error_corpus_d.py`: `-32602` for `"Unknown tool: invalid_tool_name"`, `-32601`
for `"Method not found"` — but only the message text was ever captured in the corpus; the
code itself was discarded. That code is JSON-RPC 2.0 spec-mandated, not implementation
wording: `-32601` ("Method not found") maps to `WRONG_TOOL_CALLED` for *every* MCP server
regardless of phrasing, the same way `_BOTOCORE_RE` covers every botocore service. It isn't
a clean win across the board, though — `-32602` ("Invalid params") is shared by both "unknown
tool name" and "malformed tool arguments," so the code narrows the candidate set but still
needs the message text (or a tool-name-shaped detail in `data`) to arbitrate between
`WRONG_TOOL_CALLED` and `SCHEMA_MISMATCH`. Report that split honestly rather than claiming
the code alone resolves it.

**Worked example: HTTP status codes as exception *attributes*, not message text.**
`anthropic.APIStatusError.status_code`, `openai.APIStatusError.status_code`,
`httpx.HTTPStatusError.response.status_code`, and Ollama's `ResponseError.status_code` all
carry the real HTTP status — but several of corpus D's misses never put that number *in the
message string* (`RepositoryNotFoundError`'s `"Model repo 'x' does not exist"` almost
certainly comes from a 404 that huggingface_hub's message text simply doesn't echo). The
existing `_EXTERNAL_CODE_RE`/`_external_code_match()` machinery already proves the concept
for codes that *do* appear in text (429/500/502/503) — this is the same idea applied to the
attribute instead of the string, which is exactly where the current approach structurally
cannot reach. Same caveat as MCP: a status code alone is coarser than the message — 404
alone doesn't distinguish "tool not found" from "unrelated resource not found," so this
narrows rather than replaces the existing message patterns. One concrete gap this surfaces
independent of the whole proposal: neither `_TIMEOUT_RE` nor any exception-type fallback
currently covers HTTP 408/504 at all — worth a small `_TIMEOUT_RE`/`_EXTERNAL_CODE_RE`-style
addition on its own, structural signal aside.

**Why this can't be tested against corpus D, or bolted on invisibly.** `Step` has no
`status_code`/`error_code` field — the only place a caller could carry one through today is
`Step.metadata: dict[str, Any]`, the same caller-supplied-signal mechanism `strict_idempotency`
already uses (see `CLAUDE.md`'s "Informational flags are not enforced"). Corpora A–D only
ever recorded `str(exc)` and `type(exc).__name__` (see every `gen_error_corpus*.py`), so none
of them carry a code to test this against — corpus E can't just add new sources in D's format
the way D did against C; it needs a **third field per entry** (an HTTP status or JSON-RPC code,
sourced from the real exception object, not invented) that no existing corpus has. And unlike
message text, nothing populates `Step.metadata` automatically: a wrapped agent callable would
have to catch the exception and copy `exc.status_code` (or equivalent) into `metadata` itself
before calling `record_step()`. Shipping the classifier-side matching logic alone would pass a
corpus E built to exercise it and still change nothing in production until that extraction step
is documented (or provided as an opt-in helper) for the frameworks people actually use — a gap
in *adoption*, not in the classifier, and one a corpus score can't detect.

**Recommended scoping, in order:**

1. ✅ **Done.** The `Step.metadata` convention (`metadata["http_status"]`, `metadata["json_rpc_code"]`)
   and a new `RulesClassifier` matching stage for it, validated with synthetic `Step` objects in
   unit tests — no corpus dependency, no risk to existing behavior since it only fires when the
   field is present, and only for codes with an unambiguous single-`FailureType` mapping (`-32602`
   and HTTP `404`/`400` are deliberately excluded — see `triage/classifier/rules.py`'s module
   docstring). Also closed the independent HTTP 408/504 → `TIMEOUT` gap this scoping surfaced.
   See `docs/concepts/classifiers.md`'s "Structured error codes" section for the usage contract.
2. ✅ **Done — scored once.** Corpus E (fresh sources, disjoint from A-D: MCP capturing
   `json_rpc_code` this time instead of just message text, plus Together AI, Fireworks AI,
   Replicate, Cerebras, Perplexity, DeepSeek, NVIDIA NIM, xAI) scored routing-sensitive recall
   at **44% (4/9)**, up from corpus D's 8% (1/12). Read past the headline number, though — see
   "Corpus E result" below for what actually drove it, which is not the uniform win the
   aggregate suggests.
3. **Not started, and the corpus E result changes what it should mean.** The original framing —
   "document or build the per-framework extraction step" — assumed the structural signal would
   generalize broadly once it existed. It doesn't: see below. Building an extraction helper for
   HTTP status codes specifically would mostly help nothing, since the HTTP codes real vendors
   return for `wrong_tool_called`/`schema_mismatch` are exactly the ones excluded as ambiguous.
   An MCP-specific extraction helper (reading `McpError.error.code`) is a smaller, better-justified
   version of this step — worth doing on its own, since JSON-RPC is where the signal actually
   worked. ✅ **The MCP half is done:** `mcp_error_metadata(exc)`. It changes no measured accuracy,
   and its reach is narrower than corpus E suggests: in a check against the official Python SDK
   (1.30.0 and 2.3.0), a failing *tool* call (unknown tool, bad arguments) came back as a result
   with its error flag set, not as a JSON-RPC error, so there is no code to read for those. The
   HTTP half is still not started.

**Corpus E result: the structural signal generalizes for JSON-RPC, not for HTTP.** Of corpus
E's 9 routing-sensitive entries, only the 2 carrying an MCP `json_rpc_code` (`-32601`,
`-32700`) were caught by the new structural stage. The other 7 — Together AI, Fireworks AI,
Replicate (×2), Cerebras, Perplexity, all HTTP-status vendors — used `404`, `400`, or `422` for
their "wrong tool"/"bad schema" failures, every one of them a code deliberately excluded from
`_HTTP_EXTERNAL_STATUS_CODES` as too ambiguous to map safely (see `triage/classifier/rules.py`'s
module docstring). This is not a corpus-construction artifact: it is what these vendors
actually return, cited from their own docs and bug reports (see
`scripts/gen_error_corpus_e.py`). The mechanism generalizes exactly where a protocol *spec*
guarantees a code's single meaning — JSON-RPC 2.0's `-32601` means "Method not found" for every
compliant server, full stop — and does nothing where the shared signal is only a coarse HTTP
status code with a dozen unrelated causes. Widening the HTTP table to include `404`/`400`/`422`
would recover some of this gap, at the direct cost of `RulesClassifier`'s 100%-precision
guarantee this whole design was built to protect — not a free improvement, a different tradeoff
that would need its own corpus to justify.

One more finding earned its own fix. Corpus E's design deliberately included an adversarial
case: a real MCP server (`langgenius/dify#22675`) returned `-32600` ("Invalid Request" per the
JSON-RPC spec) for what its own bug-report analysis could not rule out as a session/auth
condition, not a malformed request. It scored as a misroute (`SCHEMA_MISMATCH` instead of the
true `UNKNOWN`) on first run — the same "generic code reused for an unrelated failure" pattern
that made corpus D drop `OutputParserError` from `_SCHEMA_EXCEPTION_TYPES`. Fixed the same way:
`-32600` was dropped from `_JSON_RPC_SCHEMA_CODES` before this floor was frozen, leaving only
`-32700` (Parse error, which has no such ambiguity — it can only mean the request body failed
to parse as JSON). 100% precision on corpus E as a result. This is a second, independent data
point for a pattern worth naming explicitly: **a code a spec defines cleanly is not proof a
real implementation uses it that cleanly** — same caution that already applied to exception
type names now demonstrably applies to protocol-level codes too.

Both corpus D and corpus E are now frozen. A corpus F, if pursued, should either test a
different spec-guaranteed signal (gRPC status codes are the next obvious candidate — same
"protocol spec, not vendor convention" property that made JSON-RPC work) or confirm the
HTTP-code finding isn't an artifact of this particular vendor mix.

Real-world accuracy depends on the frameworks, models, and error message formats your agents produce — particularly SDK version and language. Reproduce both measurements with:

```bash
PYTHONPATH=. python scripts/classifier_accuracy.py   # ten-block corpus measurement
python examples/benchmark.py                         # synthetic suite
```

Add your own cases to `examples/benchmark.py`'s `CASES` list to measure coverage for your specific stack.

### Corpus F scoping: do gRPC status codes generalize the JSON-RPC result?

Corpus E found that a structural code helps where a spec fixes its meaning (JSON-RPC `-32601`,
`-32700`) and does nothing for HTTP-only vendors, whose real "wrong tool" and "bad schema" failures
use the ambiguous `404`/`400`/`422`. gRPC is another protocol whose status codes are defined by the
protocol itself, so it is the natural test of whether that finding is about JSON-RPC or about specs.

**Status: sourced and frozen, not scored.** `tests/data/error_corpus_f.json` holds 9 real, cited
entries (generator: `scripts/gen_error_corpus_f.py`), each with `metadata["grpc_status"]`.
`RulesClassifier` does not read `grpc_status`, and nothing here changes `rules.py`. **The corpus is
too small for a recall claim:** only 3 entries are routing-sensitive (two `wrong_tool_called`, one
`schema_mismatch`), against 9 in corpus E. It should grow before it is scored.

**Hypothesis, written before any scoring.** The repo's rule is that a structural code is matched only
when it has one unambiguous failure type, keeping 100% precision by construction. Applying that rule to
the gRPC spec's own wording ([status codes](https://grpc.github.io/grpc/core/md_doc_statuscodes.html)):

| Code | Spec wording | Would be matched? | Why |
|---|---|---|---|
| 4 `DEADLINE_EXCEEDED` | "The deadline expired before the operation could complete." | `timeout` | one meaning |
| 14 `UNAVAILABLE` | "The service is currently unavailable. This is most likely a transient condition ... retrying with a backoff." | `external_fault` | one meaning |
| 12 `UNIMPLEMENTED` | "The operation is not implemented or is not supported/enabled in this service." | no | "not enabled" also covers an allow list (googleapis#7591 in corpus F), where a different tool would not help |
| 8 `RESOURCE_EXHAUSTED` | "Some resource has been exhausted, perhaps a per-user quota, or perhaps the entire file system is out of space." | no | quota and message-size limits (milvus#21781) need opposite recoveries |
| 3 `INVALID_ARGUMENT` | "The client specified an invalid argument." | no | shared by a bad tool name and a bad argument shape, like JSON-RPC `-32602` |
| 7, 16 | permission / authentication | no | no recovery strategy fits |

**Prediction.** If that mapping were built, the structural signal would help only the self-healing
group (`timeout`, `external_fault`), where retry works whatever the label. It would add nothing for the
routing-sensitive types, because the gRPC codes real systems return for "wrong tool" (12) and "bad
schema" (3) are the ambiguous ones. In that case the JSON-RPC result would be about JSON-RPC's
dedicated `-32601`, not about spec-defined codes in general. The alternative, mapping 12 to
`wrong_tool_called` anyway, would likely recover both `wrong_tool_called` entries and wrongly label the
allow-list entry, which is the precision cost the repo has so far refused to pay.

**What would change this.** More routing-sensitive entries; or a finding that most `UNIMPLEMENTED`
errors in practice really are wrong-method calls. Neither is known yet. The scoring pass should happen
once, after a mapping is built from the table above and before any edit prompted by a score.

### Error messages are framework- and locale-dependent

`RulesClassifier` patterns are written for English-language error messages from major Python SDKs (OpenAI, Anthropic, LangGraph, botocore, and other common providers). If your framework surfaces errors in a different language or format, pattern coverage will be lower. In that case, supply a custom classifier or use `LLMClassifier`.

Note that `RulesClassifier(framework=...)` accepts only `"openai"`, `"anthropic"`, and `"langgraph"` for supplemental per-SDK patterns. Unknown values are silently ignored (generic patterns still apply), so a typo degrades coverage without raising.

---

## Recovery

### Rollback does not undo side effects

`ROLLBACK` restores the trajectory snapshot and any state saved via `update_state()`. It does **not** undo:

- HTTP requests already sent
- Database writes already committed
- Emails or notifications already dispatched
- Files already written to disk

If your agent must be rollback-safe, design tools to be idempotent — re-running them after rollback should produce the same result, not a duplicate. Consider using database transactions, idempotency keys on HTTP calls, or staging areas for file writes.

### record_step is an honor system

triage has no way to intercept what your agent does internally. If your agent raises an exception before calling `record_step()`, the trajectory will be empty. triage handles this by synthesizing a sentinel step from the raw exception (`action="<no steps recorded>", error=str(exc)`), so the classifier still runs — but the trajectory context will be minimal.

The implication: the more faithfully your agent calls `record_step()` for each observable action, the more accurate the classifier will be. A trajectory with one sentinel step will almost always classify as `UNKNOWN`.

### Global attempt cap

`max_recovery_attempts` (default 3) counts total attempts per `run()` call across all failure types. For a hard cross-type cap, pass `max_total_attempts=N` to `Agent.__init__` (shipped v0.4). For custom logic, inspect `ctx.attempt_history` in a strategy:

```python
async def bounded_recovery(ctx: FailureContext) -> RecoveryAction:
    if len(ctx.attempt_history) >= 3:
        return RecoveryAction.ESCALATE("Too many failures of any type.")
    return RecoveryAction.RETRY()
```

### Strategy composition

Two built-in factories cover most cases:

- `FailurePolicy.sequence(s1, s2, s3)` (v0.13) — steps through strategies in order across successive failures of the same type. Escalates once all are exhausted.
- `FailurePolicy.chain(primary, fallback, after_kinds)` (v0.4) — falls through to `fallback` when `primary` returns an action whose `kind` is in `after_kinds` (default `"escalate"`).

For logic that doesn't fit either, inspect `ctx.attempt_history` in a custom strategy:

```python
async def replan_then_rollback(ctx: FailureContext) -> RecoveryAction:
    already_replanned = any(kind == "replan" for _, kind in ctx.attempt_history)
    if already_replanned:
        return RecoveryAction.ROLLBACK()
    return RecoveryAction.REPLAN(hint="Previous plan failed. Try a different approach.")
```

---

## API

### Only async agents are supported

`Agent` wraps `async def` callables only. Synchronous agent functions must be wrapped:

```python
import asyncio
from functools import partial

def my_sync_agent(task: str, *, record_step, **kwargs) -> str:
    ...

async def async_wrapper(task: str, *, record_step, **kwargs) -> str:
    loop = asyncio.get_event_loop()
    fn = partial(my_sync_agent, task, record_step=record_step, **kwargs)
    return await loop.run_in_executor(None, fn)

agent = triage.Agent(async_wrapper, policy=policy)
```

### Streaming agents require discrete step boundaries

The step-recording model assumes your agent produces observable, discrete actions. Streaming token-by-token output has no natural step boundary. triage works with streaming agents if you call `record_step()` at meaningful boundaries — tool call starts/ends, message completions, or plan transitions — rather than per token.

### _triage_hint is a plain string

Recovery hints injected as `_triage_hint` are unstructured strings designed to be passed directly into an LLM prompt. For programmatic use, prefer `_triage_context` (a typed `TriageContext` object injected alongside `_triage_hint` on every recovery attempt since v0.4) or `triage.get_recorder()` / `triage.get_state_updater()` to avoid signature changes entirely.

---

## Concurrency

### Concurrent run() calls on a single Agent instance

As of v0.10, `Agent` isolates per-run state (`_trajectory`, `_current_state`,
`_pending_checkpoints`, `_last_checkpoint_id`, `_last_ctx`) behind a `ContextVar`
rather than plain instance attributes. Because `asyncio`/`anyio` copy the current
`contextvars.Context` when spawning a new `Task`, two concurrent `run()` calls on
the *same* `Agent` instance — each in its own task — no longer see or corrupt
each other's trajectory or state:

```python
import anyio
import triage

agent = triage.Agent(my_agent, policy=policy)

async def run_parallel(tasks: list[str]) -> list:
    results = {}
    async def go(t):
        results[t] = await agent.run(t)
    async with anyio.create_task_group() as tg:
        for t in tasks:
            tg.start_soon(go, t)
    return results
```

`Agent.clone()` still exists and remains the right tool when you want fully
independent lifecycle hooks or per-task classifier/checkpoint-store instances —
but it is no longer required just to make concurrent `run()` calls safe.

Shared `CheckpointStore` instances are safe to share across agents. As of v0.11,
`InMemoryCheckpointStore` guards its storage dict with an `anyio.Lock`, so
concurrent `save()`/`load()`/`latest()` calls no longer race on the same dict.
`SQLiteCheckpointStore` and `RedisCheckpointStore` use atomic operations.

As of v0.13, checkpoints are tagged with a `run_id` generated once per `Agent.run()`
call. The rollback path calls `latest(run_id=...)` so each run rolls back to its own
most-recent checkpoint rather than the global newest. `CheckpointStore.latest()` still
accepts no argument and returns the global latest for callers that don't need scoping.

---

## Type-checking escape hatches

`pyproject.toml` has three `[[tool.mypy.overrides]]` blocks. Each was added for a specific reason; this section keeps them from accumulating silently.

### `ignore_missing_imports = true` (all optional/third-party stubs)

Applies to: `anthropic`, `openai`, `aiosqlite`, `redis`, `langgraph`, `langchain`, `langchain_core`, `opentelemetry`, `tomllib`.

Standard override — none of those libraries ship typed stubs usable by mypy in strict mode. Removing it would require either vendoring stub packages or switching to a non-strict mypy config.

### `warn_unused_ignores = false` on three adapter/classifier modules

Applies to: `triage.policy`, `triage.classifier.llm`, `triage.adapters.langchain`.

These modules contain `# type: ignore[misc]` comments that suppress errors which only fire when the optional dependency (`langchain`, `anthropic`) is installed. When the dep is absent, mypy resolves the type to `Any` and the suppress becomes unused — triggering `[unused-ignore]`. Making the suppress conditional on the install state would require a per-file override for every possible install combination; `warn_unused_ignores = false` is the practical solution.

### `disable_error_code = ["assignment", "misc"]` on `triage.observability.*`

The conditional-import fallback pattern (`Tracer = Any`, `_otel_trace = None`) deliberately assigns incompatible types in the `except ImportError` branch. Suppressing only `[assignment]` and `[misc]` lets all other error codes (including real bugs) remain visible. Blanket `ignore_errors = true` was rejected because it would permanently uncheck the record helpers and the `id(meter)` cache logic.

---

## Multi-agent systems

`Step.agent_id: str | None = None` records which agent produced a given step (optional, `None` by default — no effect on single-agent callers), and `triage.observability.otel_ingest.trajectory_from_spans()` populates it automatically from a span's `gen_ai.agent.id`/`gen_ai.agent.name` attribute when present. `RulesClassifier`'s `LOOP_DETECTED` already catches a step repeated across two different agents, not just the same agent looping on itself — its matching was always agent-identity-agnostic, so this needed no new matching logic once the field existed.

That's as far as multi-agent detection goes today. Failures that need semantic understanding of what multiple agents actually said to each other (a handoff losing context, one agent ignoring another's output, a verifier claiming success on a broken result) aren't detectable yet — RulesClassifier has no way to reach them, and LLMClassifier's prompt doesn't yet know to look for them.

See [`docs/concepts/multi-agent-failures.md`](concepts/multi-agent-failures.md) for the full scoping against the published [MAST taxonomy](https://github.com/multi-agent-systems-failure-taxonomy/MAST) (14 failure modes, 3 categories). Phase 1 (above) shipped; phase 2 investigated the two modes that looked structurally promising (a verification-claim mismatch, an unexpected conversation reset) and found neither survives as a safe `RulesClassifier` rule — one is already covered by existing rules where it's structurally reachable at all, the other's real-world instances carry no error signature to match on. All twelve remaining modes are semantic-only and would need an `LLMClassifier` prompt extension — not built yet.

## Comparison with framework-native error handling

### vs. LangGraph

LangGraph's built-in error handling retries the full graph from the start. triage classifies the failure first and routes to a typed strategy — retry, replan, rollback, resume, escalate, or abort — with trajectory and state context available to the strategy. The two are composable: `wrap_langgraph()` adds triage's classification layer on top of a compiled LangGraph graph without replacing LangGraph's own logic.

### vs. try/except

`try/except` on exception type works well for synchronous, deterministic errors. Agent failures often carry no discriminating exception type — the same `RuntimeError` can mean a loop, a hallucination, or a network error depending on what the agent was doing before it raised. triage classifies on the trajectory, not the exception string.
