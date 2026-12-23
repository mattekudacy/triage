"""
scripts/routing_vs_retry_bench.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Does routing a failure by type beat a plain retry, on a real model?

Roadmap theme 2. A real model answers a simple tool-using task ("what is the price
of item X?") through OpenAI-compatible function calling. Each trial injects one
failure taken verbatim from a real error in corpora D, E and F: the corpus error
message, exception type name and structured codes. The failure is made *real*, not
just a string, by how the environment behaves:

  external_fault, timeout   the tool fails once with the corpus error, then works.
                            Any retry heals it ("self-healing").
  wrong_tool_called         the tool list the model sees is stale: it advertises a
                            tool name that no longer exists. Calling it fails with
                            the corpus error. Only re-fetching the tool list fixes it.
  schema_mismatch           the tool list advertises an outdated argument name.
                            Calling with it fails with the corpus error. Only
                            re-fetching the tool list fixes it.

Entries labelled anything else (``unknown``) are skipped and counted.

Five arms run every trial:

  no_recovery      the first tool error ends the trial.
  error_feedback   a standard agent loop: the tool error goes back to the model as the
                   tool result and the model may try again, within ``--max-turns``.
  blind_retry      rerun the attempt up to ``--max-retries`` times, no change.
  refresh_always   rerun up to ``--max-retries`` times and always re-fetch the tool
                   list first ("do every recovery, no classification").
  triage           ``triage.Agent`` with the chosen classifier (``--classifier``:
                   ``rules`` default, ``hybrid``, or ``oracle``, which returns the
                   corpus label and so shows the ceiling routing could reach). WRONG_TOOL_CALLED and
                   SCHEMA_MISMATCH re-fetch the tool list, EXTERNAL_FAULT and TIMEOUT
                   retry unchanged, anything else escalates.

What it answers, and what it does not:

* ``triage`` vs ``blind_retry`` / ``error_feedback``: does classification + routing
  recover failures a plain retry cannot?
* ``triage`` vs ``refresh_always``: does *classifying* add anything over doing every
  recovery every time? In this environment re-fetching is cheap, so expect a tie or a
  loss on success rate; the cost columns are where a difference would show.
* The stale-tool-list mechanism is one cause of wrong-tool and schema errors. A model
  that invents a tool name from a correct list is a different cause and not tested.
* The corpus strings mention their original tool names, not this bench's, so
  ``error_feedback`` cannot fix a stale list from the message alone. That is the case
  this bench is about, and it is stated here so nobody reads the gap as general.

Corpora D and E are frozen held-out data. Using their strings here does not tune
anything, but do NOT edit ``triage/classifier/rules.py`` in response to this output.

Model failures (rate limits, network) are retried inside the harness and a trial that
still fails is excluded and counted as ``harness_error``, so a 429 from the bench's own
model is never scored as a recovery.

Run (open by default: local Ollama unless configured otherwise)::

    pip install -e ".[openai]"
    # Ollama: ollama pull llama3.2
    PYTHONPATH=. python scripts/routing_vs_retry_bench.py --runs 3 --out bench.json

    # Groq or any OpenAI-compatible server:
    export TRIAGE_LLM_BASE_URL=https://api.groq.com/openai/v1
    export TRIAGE_LLM_API_KEY=$GROQ_API_KEY
    PYTHONPATH=. python scripts/routing_vs_retry_bench.py --model openai/gpt-oss-120b --runs 3

    # Wiring check with a scripted fake model. NOT a measurement:
    PYTHONPATH=. python scripts/routing_vs_retry_bench.py --stub
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import triage
from triage.classifier.rules import RulesClassifier
from triage.taxonomy import FailureType, Step

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "tests" / "data"
_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_OLLAMA_MODEL = "llama3.2"

SELF_HEALING = ("external_fault", "timeout")
ROUTING_SENSITIVE = ("wrong_tool_called", "schema_mismatch")
ARMS = ("no_recovery", "error_feedback", "blind_retry", "refresh_always", "triage")

PRICES = {"A-100": "12.50", "B-204": "7.25", "C-318": "99.00"}
TOOL = "lookup_price"
STALE_TOOL = "get_item_price"
ARG = "item_id"
STALE_ARG = "sku"


# ── model access ──────────────────────────────────────────────────────────────


@dataclass
class ModelReply:
    content: str | None
    tool_calls: list[tuple[str, str, dict[str, Any]]]  # (call_id, name, arguments)
    tokens: int = 0


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply: ...


class HarnessError(Exception):
    """The bench's own model call failed. Never a scored failure."""


class OpenAIChat:
    """OpenAI-compatible chat with tools (Ollama, Groq, OpenAI, vLLM, ...)."""

    def __init__(self, base_url: str, model: str, api_key: str, attempts: int = 4) -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._attempts = attempts

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        last: Exception | None = None
        for i in range(self._attempts):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,  # type: ignore[arg-type,unused-ignore]
                    tools=tools,  # type: ignore[arg-type,unused-ignore]
                    temperature=0,
                )
                break
            except Exception as exc:  # rate limit, network: back off, never score it
                last = exc
                time.sleep(2**i)
        else:
            raise HarnessError(f"model call failed {self._attempts}x: {last!r}")
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append((tc.id, tc.function.name, args if isinstance(args, dict) else {}))
        tokens = resp.usage.total_tokens if resp.usage else 0
        return ModelReply(msg.content, calls, tokens)


class StubChat:
    """Scripted stand-in: calls the first advertised tool with its first parameter set
    to the item id, then answers with the tool result. For wiring checks only."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        last = messages[-1]
        if last["role"] == "tool" and not last["content"].startswith("ERROR"):
            return ModelReply(last["content"], [])
        fn = tools[0]["function"]
        param = next(iter(fn["parameters"]["properties"]))
        item = next(k for k in PRICES if k in messages[1]["content"])
        n = sum(1 for m in messages if m["role"] == "assistant")
        return ModelReply(None, [(f"c{n}", fn["name"], {param: item})])


# ── environment: one trial's tools and its injected fault ────────────────────


def _manifest(name: str, arg: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "Return the price of an item in USD.",
                "parameters": {
                    "type": "object",
                    "properties": {arg: {"type": "string", "description": "Item identifier"}},
                    "required": [arg],
                },
            },
        }
    ]


class InjectedError(Exception):
    pass


def _make_exc(entry: dict[str, Any]) -> Exception:
    name = str(entry.get("exception_type") or "InjectedError")
    cls = type(name if name.isidentifier() else "InjectedError", (InjectedError,), {})
    exc: Exception = cls(entry["error"])
    return exc


@dataclass
class Environment:
    entry: dict[str, Any]
    stale: bool = False  # the advertised tool list is out of date
    transient_left: int = 0
    refreshes: int = 0

    @classmethod
    def for_entry(cls, entry: dict[str, Any]) -> Environment:
        label = entry["label"]
        return cls(
            entry=entry,
            stale=label in ROUTING_SENSITIVE,
            transient_left=1 if label in SELF_HEALING else 0,
        )

    def manifest(self) -> list[dict[str, Any]]:
        label = self.entry["label"]
        if self.stale and label == "wrong_tool_called":
            return _manifest(STALE_TOOL, ARG)
        if self.stale and label == "schema_mismatch":
            return _manifest(TOOL, STALE_ARG)
        return _manifest(TOOL, ARG)

    def refresh(self) -> None:
        self.refreshes += 1
        self.stale = False

    def call(self, name: str, args: dict[str, Any]) -> str:
        if name != TOOL or ARG not in args:
            raise _make_exc(self.entry)
        if self.transient_left:
            self.transient_left -= 1
            raise _make_exc(self.entry)
        return PRICES.get(str(args[ARG]), "unknown item")


# ── one attempt of the agent loop ─────────────────────────────────────────────


@dataclass
class Counters:
    model_calls: int = 0
    tokens: int = 0


def _attempt(
    model: ChatModel,
    env: Environment,
    item: str,
    counters: Counters,
    *,
    max_turns: int,
    feed_errors: bool,
    record_step: Callable[[Step], None] | None = None,
) -> str:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "Use the tools to answer. Reply with only the price as a number.",
        },
        {"role": "user", "content": f"What is the price of item {item}?"},
    ]
    tools = env.manifest()
    for turn in range(max_turns):
        reply = model.chat(messages, tools)
        counters.model_calls += 1
        counters.tokens += reply.tokens
        if not reply.tool_calls:
            return reply.content or ""
        messages.append(
            {
                "role": "assistant",
                "content": reply.content or "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": n, "arguments": json.dumps(a)},
                    }
                    for cid, n, a in reply.tool_calls
                ],
            }
        )
        for cid, name, args in reply.tool_calls:
            try:
                result = env.call(name, args)
            except InjectedError as exc:
                if record_step is not None:
                    record_step(
                        Step(
                            index=turn,
                            action="tool_call",
                            tool_called=name,
                            tool_input=args,
                            error=str(exc),
                            exception_type=type(exc).__name__,
                            metadata=dict(env.entry.get("metadata") or {}),
                        )
                    )
                if not feed_errors:
                    raise
                result = f"ERROR {type(exc).__name__}: {exc}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})
    raise TimeoutError("agent loop hit max_turns without a final answer")


def _correct(answer: str, item: str) -> bool:
    return PRICES[item] in answer.replace("$", "") or PRICES[item].rstrip("0").rstrip(".") in answer


# ── arms ──────────────────────────────────────────────────────────────────────


@dataclass
class Trial:
    corpus: str
    index: int
    label: str
    arm: str
    run: int
    success: bool = False
    attempts: int = 0
    model_calls: int = 0
    tokens: int = 0
    refreshes: int = 0
    classified_as: list[str] = field(default_factory=list)
    harness_error: bool = False
    error: str | None = None


async def _run_arm(
    arm: str,
    model: ChatModel,
    entry: dict[str, Any],
    item: str,
    trial: Trial,
    *,
    max_retries: int,
    max_turns: int,
    classifier: Any,
) -> None:
    env = Environment.for_entry(entry)
    c = Counters()
    answer: str | None = None
    try:
        if arm == "no_recovery":
            trial.attempts = 1
            answer = _attempt(model, env, item, c, max_turns=max_turns, feed_errors=False)
        elif arm == "error_feedback":
            trial.attempts = 1
            answer = _attempt(model, env, item, c, max_turns=max_turns, feed_errors=True)
        elif arm in ("blind_retry", "refresh_always"):
            for attempt in range(max_retries + 1):
                trial.attempts = attempt + 1
                if attempt and arm == "refresh_always":
                    env.refresh()
                try:
                    answer = _attempt(model, env, item, c, max_turns=max_turns, feed_errors=False)
                    break
                except HarnessError:
                    raise
                except Exception as exc:
                    trial.error = f"{type(exc).__name__}: {exc}"
        elif arm == "triage":
            answer = await _run_triage(
                model,
                env,
                item,
                c,
                trial,
                max_retries=max_retries,
                max_turns=max_turns,
                classifier=classifier,
            )
        else:
            raise ValueError(arm)
    except HarnessError as exc:
        trial.harness_error = True
        trial.error = str(exc)
    except Exception as exc:
        trial.error = f"{type(exc).__name__}: {exc}"
    trial.success = answer is not None and not trial.harness_error and _correct(answer, item)
    trial.model_calls, trial.tokens, trial.refreshes = c.model_calls, c.tokens, env.refreshes


async def _run_triage(
    model: ChatModel,
    env: Environment,
    item: str,
    c: Counters,
    trial: Trial,
    *,
    max_retries: int,
    max_turns: int,
    classifier: Any,
) -> str:
    async def refresh(ctx: Any) -> triage.RecoveryAction:
        return triage.RecoveryAction.RETRY(inject={"_bench_refresh": True})

    async def retry(ctx: Any) -> triage.RecoveryAction:
        return triage.RecoveryAction.RETRY(inject={"_bench_refresh": False})

    policy = triage.FailurePolicy(
        WRONG_TOOL_CALLED=refresh,
        SCHEMA_MISMATCH=refresh,
        EXTERNAL_FAULT=retry,
        TIMEOUT=retry,
        default=triage.FailurePolicy.escalate_by_default(),
    )

    def fn(task: str, *, record_step: Callable[[Step], None], **kw: Any) -> str:
        trial.attempts += 1
        ctx = kw.get("_triage_context")
        if ctx is not None:
            trial.classified_as.append(str(ctx.failure_type.value))
        if kw.get("_bench_refresh"):
            env.refresh()
        return _attempt(
            model, env, item, c, max_turns=max_turns, feed_errors=False, record_step=record_step
        )

    def on_failure(ctx: Any) -> None:
        if ctx.failure_type is FailureType.UNKNOWN:
            trial.classified_as.append("unknown")

    agent = triage.Agent(
        fn,
        policy=policy,
        classifier=classifier,
        max_recovery_attempts=max_retries,
        on_failure=on_failure,
    )
    try:
        result: str = await agent.run(f"price of {item}")
        return result
    except (triage.TriageEscalationError, triage.TriageAbortError) as exc:
        cause = exc.__cause__ or exc.__context__
        if isinstance(cause, HarnessError):
            raise cause from None
        raise


# ── scoring ───────────────────────────────────────────────────────────────────


def load_entries(
    corpora: list[str],
) -> tuple[list[tuple[str, int, dict[str, Any]]], dict[str, int]]:
    entries: list[tuple[str, int, dict[str, Any]]] = []
    skipped: dict[str, int] = {}
    for name in corpora:
        data = json.loads((_DATA / f"error_corpus_{name}.json").read_text())
        for i, e in enumerate(data):
            if e["label"] in SELF_HEALING + ROUTING_SENSITIVE:
                entries.append((name, i, e))
            else:
                skipped[e["label"]] = skipped.get(e["label"], 0) + 1
    return entries, skipped


def summarize(trials: list[Trial]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        arm_out: dict[str, Any] = {}
        for group, labels in (
            ("self_healing", SELF_HEALING),
            ("routing_sensitive", ROUTING_SENSITIVE),
        ):
            ts = [t for t in trials if t.arm == arm and t.label in labels and not t.harness_error]
            n = len(ts)
            arm_out[group] = {
                "success": sum(t.success for t in ts),
                "n": n,
                "mean_model_calls": round(sum(t.model_calls for t in ts) / n, 2) if n else None,
                "mean_tokens": round(sum(t.tokens for t in ts) / n, 1) if n else None,
            }
        arm_out["harness_errors"] = sum(1 for t in trials if t.arm == arm and t.harness_error)
        out[arm] = arm_out
    triage_ts = [t for t in trials if t.arm == "triage" and not t.harness_error]
    hits = sum(1 for t in triage_ts if t.classified_as and t.classified_as[0] == t.label)
    out["triage_first_classification_correct"] = {"hits": hits, "n": len(triage_ts)}
    return out


def format_report(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        f"model={meta['model']}  corpora={','.join(meta['corpora'])}  runs={meta['runs']}  "
        f"classifier={meta['classifier']}  max_retries={meta['max_retries']}",
        f"skipped labels: {meta['skipped'] or 'none'}",
        "",
        f"{'arm':<16}{'self-healing':>16}{'routing-sensitive':>20}{'calls/trial':>14}"
        f"{'tokens/trial':>14}{'harness err':>13}",
    ]
    for arm in ARMS:
        a = summary[arm]
        sh, rs = a["self_healing"], a["routing_sensitive"]
        n = sh["n"] + rs["n"]
        calls = (
            ((sh["mean_model_calls"] or 0) * sh["n"] + (rs["mean_model_calls"] or 0) * rs["n"]) / n
            if n
            else 0
        )
        toks = (
            ((sh["mean_tokens"] or 0) * sh["n"] + (rs["mean_tokens"] or 0) * rs["n"]) / n
            if n
            else 0
        )
        lines.append(
            f"{arm:<16}{sh['success']:>9}/{sh['n']:<6}{rs['success']:>12}/{rs['n']:<7}"
            f"{calls:>14.2f}{toks:>14.0f}{a['harness_errors']:>13}"
        )
    c = summary["triage_first_classification_correct"]
    lines += ["", f"triage first classification matched the corpus label: {c['hits']}/{c['n']}"]
    if meta.get("stub"):
        lines += ["", "STUB MODEL: wiring check only, not a measurement."]
    return "\n".join(lines)


class OracleClassifier:
    """Returns the corpus label: the ceiling routing could reach with a perfect classifier."""

    def __init__(self, label: str) -> None:
        self._label = FailureType(label)

    def classify(self, trajectory: Any, task: str) -> FailureType:  # noqa: ARG002
        return self._label


def _make_classifier(name: str, entry: dict[str, Any]) -> Any:
    if name == "oracle":
        return OracleClassifier(entry["label"])
    if name == "rules":
        return RulesClassifier()
    if name == "hybrid":
        from triage.classifier.hybrid import HybridClassifier
        from triage.classifier.llm import LLMClassifier

        return HybridClassifier(
            llm=LLMClassifier(
                model=os.environ.get("TRIAGE_LLM_MODEL", _DEFAULT_OLLAMA_MODEL),
                base_url=os.environ.get("TRIAGE_LLM_BASE_URL", _DEFAULT_OLLAMA_BASE_URL),
                api_key=os.environ.get("TRIAGE_LLM_API_KEY", "ollama"),
            )
        )
    raise SystemExit(f"unknown classifier {name!r}")


_FAIL_FAST_TRIALS = 8  # an all-harness-error prefix this long means the endpoint is dead


async def run_bench(
    model: ChatModel,
    *,
    corpora: list[str],
    runs: int,
    max_retries: int,
    max_turns: int,
    classifier_name: str,
    limit: int | None = None,
    arms: tuple[str, ...] = ARMS,
) -> tuple[list[Trial], dict[str, int]]:
    entries, skipped = load_entries(corpora)
    if limit is not None:
        entries = entries[:limit]
    items = list(PRICES)
    trials: list[Trial] = []
    seen_errors: set[str] = set()
    for run in range(runs):
        for k, (corpus, idx, entry) in enumerate(entries):
            item = items[(k + run) % len(items)]
            for arm in arms:
                t = Trial(corpus=corpus, index=idx, label=entry["label"], arm=arm, run=run)
                await _run_arm(
                    arm,
                    model,
                    entry,
                    item,
                    t,
                    max_retries=max_retries,
                    max_turns=max_turns,
                    classifier=_make_classifier(classifier_name, entry),
                )
                trials.append(t)
                if t.harness_error:
                    if t.error not in seen_errors:
                        seen_errors.add(t.error or "")
                        print(
                            f"harness error ({t.arm}, {t.corpus}#{t.index}): {t.error}",
                            file=sys.stderr,
                        )
                    if len(trials) == _FAIL_FAST_TRIALS and all(x.harness_error for x in trials):
                        raise SystemExit(
                            f"first {_FAIL_FAST_TRIALS} trials all failed with harness errors: "
                            "the model endpoint is unreachable or rejecting calls; aborting"
                        )
        print(f"run {run + 1}/{runs} done ({len(trials)} trials)", file=sys.stderr)
    return trials, skipped


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    p.add_argument("--model", default=None)
    p.add_argument("--corpora", default="d,e,f", help="comma list from d,e,f")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument(
        "--classifier",
        choices=("rules", "hybrid", "oracle"),
        default="rules",
        help="oracle = perfect labels, the ceiling for routing",
    )
    p.add_argument("--limit", type=int, default=None, help="first N entries (smoke test)")
    p.add_argument("--out", type=Path, default=None, help="write trials + summary as JSON")
    p.add_argument("--stub", action="store_true", help="scripted fake model; not a measurement")
    args = p.parse_args(argv)

    if args.stub:
        model: ChatModel = StubChat()
        model_name = "stub"
    else:
        base_url = os.environ.get("TRIAGE_LLM_BASE_URL", _DEFAULT_OLLAMA_BASE_URL)
        model_name = args.model or os.environ.get("TRIAGE_LLM_MODEL", _DEFAULT_OLLAMA_MODEL)
        try:
            import openai  # noqa: F401
        except ImportError:
            raise SystemExit("Missing dependency: pip install -e '.[openai]'") from None
        model = OpenAIChat(base_url, model_name, os.environ.get("TRIAGE_LLM_API_KEY", "ollama"))

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    trials, skipped = asyncio.run(
        run_bench(
            model,
            corpora=corpora,
            runs=args.runs,
            max_retries=args.max_retries,
            max_turns=args.max_turns,
            classifier_name=args.classifier,
            limit=args.limit,
        )
    )
    meta = {
        "model": model_name,
        "corpora": corpora,
        "runs": args.runs,
        "classifier": args.classifier,
        "max_retries": args.max_retries,
        "max_turns": args.max_turns,
        "skipped": skipped,
        "stub": args.stub,
        "triage_version": triage.__version__,
    }
    summary = summarize(trials)
    print(format_report(summary, meta))
    if args.out:
        args.out.write_text(
            json.dumps(
                {"meta": meta, "summary": summary, "trials": [asdict(t) for t in trials]}, indent=2
            )
        )
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
