"""
scripts/hybrid_ambiguity_accuracy.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Measures a mechanism corpus D could only demonstrate with n=1: how often does
HybridClassifier overturn a correct, conservative RulesClassifier UNKNOWN into
a confident wrong guess?

Background — see README.md's "Does LLMClassifier/HybridClassifier actually
close the gap?" and docs/known-limitations.md's "LLMClassifier/HybridClassifier
close the recall gap, but not the precision gap". Corpus D's one true-`unknown`
entry (a genuinely out-of-taxonomy IAM string) was correctly classified UNKNOWN
by RulesClassifier — and HybridClassifier overturned it into a wrong concrete
guess in every LLM-involving run. That's a confirmed mechanism:
HybridClassifier.classify() is `if rules_result is not UNKNOWN: return it; else
ask the LLM` — unconditional, with no way to tell "rules doesn't recognize this
wording, but a real answer exists" from "this genuinely has no answer." n=1 is
not a measured rate. This script scores tests/data/error_corpus_ambiguous.json
(16 entries: 12 genuinely out-of-taxonomy, 4 real-but-obliquely-phrased) to get
one.

Two questions, two groups:

  unknown_labeled (12) — RulesClassifier correctly says UNKNOWN for all of
  these (verified at corpus-build time; see gen_error_corpus_ambiguous.py).
  HybridClassifier escalates every one to the LLM. The OVERRIDE RATE is how
  many of those 12 come back as something other than UNKNOWN — every one of
  those is a correct, safe answer turned into a wrong, confident one.

  tricky_but_classifiable (4) — real FailureTypes, phrased obliquely enough
  that RulesClassifier also can't match them (same escalation). Recall here
  answers the other half of the question: does caution about the ambiguous
  group cost recall on genuinely answerable-but-awkwardly-phrased failures,
  or are these independent?

Does NOT touch rules.py or any corpus file — read-only, same discipline as
llm_classifier_accuracy.py. NOT a frozen benchmark: this corpus is designed
to grow over time (see its module docstring), and LLM results are
non-deterministic run to run. No CI-enforced floor.

Requires an LLM backend — open by default, no key needed. Same
backend-resolution rules as llm_classifier_accuracy.py: with nothing
configured this talks to a local Ollama server; set an Anthropic credential
or TRIAGE_LLM_BASE_URL to use something else. See that script's module
docstring and docs/concepts/classifiers.md's "Open by default" note.

    ollama pull llama3.2   # once
    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py

    ANTHROPIC_API_KEY=sk-ant-... PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py

    TRIAGE_LLM_BASE_URL=https://ollama.com/v1 \\
    TRIAGE_LLM_API_KEY=... TRIAGE_LLM_MODEL=gpt-oss:120b TRIAGE_LLM_MAX_TOKENS=500 \\
    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py

Pass --confidence-threshold to score HybridClassifier's confidence-gated
fallback (see HybridClassifier's docstring) instead of its original
unconditional one — omit it to reproduce the original baseline exactly. Try
a few values and compare the override rate / recall tradeoff; no default is
given here because it needs calibrating against your own labeled data:

    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py --confidence-threshold 0.7

Picking a threshold: --sweep and --score-holdout
------------------------------------------------
Comparing separate runs mixes the threshold's effect with run-to-run noise.
--sweep calls the model once per entry, then scores every threshold against
those same answers (replayed through HybridClassifier's real gate) and
suggests one. It reads training data only: corpus A, B, C and the ambiguous
corpus. Only entries RulesClassifier leaves UNKNOWN reach the model.

--score-holdout then scores the chosen value on corpora D and E. Run it once:
trying another value after seeing the result turns D and E into training data.

    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py \\
        --sweep --repeats 3 --out sweep.json
    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py \\
        --score-holdout --confidence-threshold <chosen> --out holdout.json

System One models (Jev / Laya)
------------------------------
--systemone swaps LLMClassifier for SystemOneClassifier in --sweep and
--score-holdout. With a local Laya server (no account or key):

    pip install "laya[serve]" && laya-serve     # in another terminal
    TRIAGE_SYSTEMONE_BASE_URL=http://localhost:8000 \\
    PYTHONPATH=. python scripts/hybrid_ambiguity_accuracy.py \\
        --systemone --sweep --out systemone_sweep.json

For hosted Jev, set TYPESAFE_API_KEY instead of the base URL. Its probabilities
are not LLMClassifier's self-reported confidence, so a threshold does not carry
over from one to the other.

Run:
    PYTHONPATH=. .venv/bin/python scripts/hybrid_ambiguity_accuracy.py \\
        [--model MODEL] [--max-tokens N] [--confidence-threshold FLOAT] \\
        [--sweep [--repeats N] | --score-holdout] [--out FILE] [--systemone]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from triage.classifier.base import ClassificationResult
from triage.classifier.hybrid import HybridClassifier
from triage.classifier.llm import (
    _CONFIDENCE_NUMBER_RE,
    _CONFIDENCE_SYSTEM_PROMPT,
    _SYSTEM_PROMPT,
    LLMClassifier,
    _is_retryable,
)
from triage.classifier.rules import RulesClassifier
from triage.classifier.systemone import SystemOneClassifier, _parse_answer
from triage.classifier.systemone import _is_retryable as _is_retryable_http
from triage.taxonomy import FailureType, Step
from triage.trajectory import Trajectory

CORPUS_PATH = Path("tests/data/error_corpus_ambiguous.json")
_TRAINING_PATHS = [Path(f"tests/data/error_corpus_{n}.json") for n in "abc"] + [CORPUS_PATH]
_HOLDOUT_PATHS = [Path(f"tests/data/error_corpus_{n}.json") for n in "de"]
_SELF_HEALING = {"external_fault", "timeout"}
_ROUTING_SENSITIVE = {"wrong_tool_called", "schema_mismatch"}
_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_OLLAMA_MODEL = "llama3.2"
_DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"


def _resolve_backend(cli_model: str | None) -> tuple[str | None, str]:
    """See llm_classifier_accuracy.py's version for the full rationale —
    open-by-default: local Ollama unless the caller explicitly configured
    an Anthropic credential or a TRIAGE_LLM_BASE_URL."""
    base_url = os.environ.get("TRIAGE_LLM_BASE_URL")
    env_model = os.environ.get("TRIAGE_LLM_MODEL")
    has_anthropic_key = bool(
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("TRIAGE_LLM_API_KEY")
    )
    if base_url:
        return base_url, cli_model or env_model or _DEFAULT_ANTHROPIC_MODEL
    if has_anthropic_key:
        return None, cli_model or env_model or _DEFAULT_ANTHROPIC_MODEL
    return _DEFAULT_OLLAMA_BASE_URL, cli_model or env_model or _DEFAULT_OLLAMA_MODEL


def _trajectory_for(entry: dict[str, Any]) -> Trajectory:
    t = Trajectory()
    t.append(
        Step(
            index=0,
            action="test",
            error=entry["error"],
            exception_type=entry.get("exception_type"),
            metadata=entry.get("metadata") or {},
        )
    )
    return t


def _check_backend_installed(base_url: str | None) -> None:
    """See llm_classifier_accuracy.py — same check, duplicated per this
    repo's convention of self-contained scripts."""
    pkg, extra = ("openai", "openai") if base_url else ("anthropic", "anthropic")
    try:
        __import__(pkg)
    except ImportError:
        reason = f"base_url={base_url!r}" if base_url else "no base_url — Anthropic backend"
        raise SystemExit(
            f"Missing dependency: '{pkg}' is not installed ({reason}).\n"
            f"  pip install triage-agent[{extra}]"
        ) from None


def _sanity_check(clf: LLMClassifier) -> None:
    """Refuse to score a backend that cannot answer a trivial case. Uses
    _call() so an auth, model-name or network error is shown as itself
    instead of as the UNKNOWN that classify() would turn it into."""
    raw = _call(clf, {"error": "HTTP 429 Too Many Requests"}, _SYSTEM_PROMPT)
    if clf._parse_response(raw) != FailureType.EXTERNAL_FAULT:
        print(
            "SANITY CHECK FAILED: expected 'external_fault' for an unambiguous "
            f"'429 Too Many Requests', the model replied {raw[:200]!r}.",
            file=sys.stderr,
        )
        raise SystemExit(1)


# ── --sweep / --score-holdout ────────────────────────────────────────────────


class _Replay:
    """Hands HybridClassifier one recorded answer, so thresholds are scored by
    the library's own gate rather than a copy of it."""

    def __init__(self, result: ClassificationResult) -> None:
        self._result = result

    def classify_with_confidence(self, trajectory: Trajectory, task: str) -> ClassificationResult:
        return self._result


_T = TypeVar("_T")


def _with_retries(request: Callable[[], _T], is_retryable: Callable[[Exception], bool]) -> _T:
    """Run one model request, aborting the script if it cannot be completed. The
    public classify() methods turn any error into UNKNOWN, which here would be
    scored as a correct, cautious answer."""
    # Waits 1+2+4+8+16+32s, enough to outlast a per-minute rate limit.
    attempts = 7
    for attempt in range(attempts):
        try:
            return request()
        except Exception as exc:
            if attempt < attempts - 1 and is_retryable(exc):
                time.sleep(2**attempt)
                continue
            raise SystemExit(
                f"Model call failed, nothing scored: {type(exc).__name__}: {exc}"
            ) from exc
    raise AssertionError("unreachable")


def _call(llm: LLMClassifier, entry: dict[str, Any], system_prompt: str) -> str:
    prompt = llm._build_prompt(_trajectory_for(entry), "task")
    raw = _with_retries(lambda: llm._call_sync(prompt, system_prompt=system_prompt), _is_retryable)
    if not raw.strip():
        raise SystemExit("Empty LLM response, nothing scored — try a larger --max-tokens.")
    return raw


def _call_systemone(
    clf: SystemOneClassifier, entry: dict[str, Any]
) -> tuple[ClassificationResult, dict[str, Any]]:
    payload = clf._build_payload(_trajectory_for(entry), "task")
    body = _with_retries(lambda: clf._post(payload), _is_retryable_http)
    try:
        return _parse_answer(body), body
    except (KeyError, TypeError) as exc:
        raise SystemExit(f"Unexpected response, nothing scored: {str(body)[:200]!r}") from exc


def _answer(llm: LLMClassifier | SystemOneClassifier, entry: dict[str, Any]) -> dict[str, Any]:
    """The model's ungated and confidence-scored answers for one entry."""
    if isinstance(llm, SystemOneClassifier):
        # One request carries both: the choice, and the probability it is gated on.
        result, body = _call_systemone(llm, entry)
        choice = body["answers"]["failure_type"]["choice"]
        return {
            "ungated": result.failure_type.value,
            "predicted": result.failure_type.value,
            "confidence": result.confidence,
            "raw": json.dumps(body),
            "malformed": choice != result.failure_type.value,
        }
    plain = _call(llm, entry, _SYSTEM_PROMPT)
    scored = _call(llm, entry, _CONFIDENCE_SYSTEM_PROMPT)
    result = llm._parse_confidence_response(scored)
    return {
        "ungated": llm._parse_response(plain).value,
        "predicted": result.failure_type.value,
        "confidence": result.confidence,
        "raw": scored,
        "malformed": _is_malformed(scored),
    }


def _is_malformed(raw: str) -> bool:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    known = {ft.value for ft in FailureType}
    return (
        len(lines) < 2
        or lines[0].lower() not in known
        or not any(_CONFIDENCE_NUMBER_RE.search(ln) for ln in lines[1:])
    )


def _collect(
    llm: LLMClassifier | SystemOneClassifier, paths: list[Path], repeats: int
) -> list[dict[str, Any]]:
    """One sample per entry per repeat. Entries RulesClassifier already answers
    never reach the model, so no threshold can change them."""
    rules = RulesClassifier()
    samples: list[dict[str, Any]] = []
    for path in paths:
        for index, entry in enumerate(json.loads(path.read_text())):
            rules_result = rules.classify(_trajectory_for(entry), "task")
            sample: dict[str, Any] = {
                "corpus": path.stem.removeprefix("error_corpus_"),
                "index": index,
                "label": entry["label"],
                "error": entry["error"],
                "rules": rules_result.value,
            }
            if rules_result is not FailureType.UNKNOWN:
                samples.append(sample)
                continue
            for repeat in range(repeats):
                samples.append({**sample, "repeat": repeat, **_answer(llm, entry)})
    return samples


def _gated(sample: dict[str, Any], threshold: float) -> str:
    """HybridClassifier's answer for a recorded sample at ``threshold``."""
    if "confidence" not in sample:
        return str(sample["rules"])
    replay = _Replay(
        ClassificationResult(FailureType(sample["predicted"]), float(sample["confidence"]))
    )
    hybrid = HybridClassifier(llm=replay, confidence_threshold=threshold)
    return hybrid.classify(_trajectory_for(sample), "task").value


def _hits(samples: list[dict[str, Any]], answers: list[str], labels: set[str]) -> tuple[int, int]:
    pairs = [(s, a) for s, a in zip(samples, answers, strict=True) if s["label"] in labels]
    return sum(a == s["label"] for s, a in pairs), len(pairs)


def _evaluate(samples: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Scores the escalated samples only. ``score`` is the mean of the share of
    true-unknowns kept UNKNOWN and the share of answerable failures recovered,
    so the larger unknown group cannot dominate by itself."""
    escalated = [s for s in samples if "confidence" in s]
    answers = [_gated(s, threshold) for s in escalated]
    answerable = {ft.value for ft in FailureType} - {"unknown"}
    kept, n_unknown = _hits(escalated, answers, {"unknown"})
    recovered, n_answerable = _hits(escalated, answers, answerable)
    score = (kept / n_unknown + recovered / n_answerable) / 2 if n_unknown and n_answerable else 0.0
    return {
        "threshold": threshold,
        "kept": kept,
        "n_unknown": n_unknown,
        "recovered": recovered,
        "n_answerable": n_answerable,
        "score": score,
    }


def _choose_threshold(samples: list[dict[str, Any]]) -> tuple[float | None, list[dict[str, Any]]]:
    """Return (suggested threshold, one table row per distinct behaviour).

    The gate is ``confidence >= threshold``, so every threshold in (previous
    observed confidence, p] behaves like p. Take the widest run of best-scoring
    intervals and suggest its midpoint, to leave margin on both sides. Returns
    None when nothing beats 0.5, which refusing every answer already scores.
    """
    points = sorted({0.0, 1.0} | {float(s["confidence"]) for s in samples if "confidence" in s})
    rows = [_evaluate(samples, p) for p in points]
    best = max(row["score"] for row in rows)
    if best <= 0.5:
        return None, rows
    runs: list[tuple[float, float]] = []
    previous_best = False
    for i, row in enumerate(rows):
        is_best = row["score"] == best
        if is_best:
            low = runs.pop()[0] if previous_best else (points[i - 1] if i else 0.0)
            runs.append((low, points[i]))
        previous_best = is_best
    low, high = max(runs, key=lambda run: (run[1] - run[0], run[1]))
    middle = round((low + high) / 2, 3)
    return (middle if low < middle <= high else high), rows


def _print_sweep(samples: list[dict[str, Any]]) -> None:
    escalated = [s for s in samples if "confidence" in s]
    chosen, rows = _choose_threshold(samples)
    ungated = [s["ungated"] for s in escalated]
    kept, n_unknown = _hits(escalated, ungated, {"unknown"})
    recovered, n_answerable = _hits(
        escalated, ungated, {ft.value for ft in FailureType} - {"unknown"}
    )
    print(f"Training samples that reached the model: {len(escalated)}")
    print(f"  true unknown: {n_unknown}   answerable: {n_answerable}")
    print(f"Malformed confidence replies: {sum(s['malformed'] for s in escalated)}")
    print()
    print(f"{'threshold':>10} {'override rate':>16} {'recall':>12} {'score':>7}")
    print(f"{'ungated':>10} {f'{n_unknown - kept}/{n_unknown}':>16} ", end="")
    print(f"{f'{recovered}/{n_answerable}':>12} {'-':>7}")
    for row in rows:
        overridden = f"{row['n_unknown'] - row['kept']}/{row['n_unknown']}"
        recall = f"{row['recovered']}/{row['n_answerable']}"
        print(f"{row['threshold']:>10.3f} {overridden:>16} {recall:>12} {row['score']:>7.3f}")
    print()
    if chosen is None:
        print("No useful threshold: none scores better than refusing every answer.")
        return
    row = _evaluate(samples, chosen)
    print(f"Suggested threshold: {chosen}")
    print(
        f"  override rate {row['n_unknown'] - row['kept']}/{row['n_unknown']}, "
        f"recall {row['recovered']}/{row['n_answerable']} on training data"
    )


def _print_holdout(samples: list[dict[str, Any]], threshold: float) -> None:
    for corpus in sorted({s["corpus"] for s in samples}):
        # Repeats are forced to 1 here, so each entry appears exactly once.
        entries = [s for s in samples if s["corpus"] == corpus]
        configs = {
            "rules only": [s["rules"] for s in entries],
            "hybrid, ungated": [s.get("ungated", s["rules"]) for s in entries],
            f"hybrid >= {threshold}": [_gated(s, threshold) for s in entries],
        }
        print(f"Corpus {corpus.upper()} (held out, {len(entries)} entries)")
        for name, answers in configs.items():
            healing, n_healing = _hits(entries, answers, _SELF_HEALING)
            routing, n_routing = _hits(entries, answers, _ROUTING_SENSITIVE)
            kept, n_unknown = _hits(entries, answers, {"unknown"})
            named = [(s, a) for s, a in zip(entries, answers, strict=True) if a != "unknown"]
            right = sum(a == s["label"] for s, a in named)
            print(
                f"  {name:20} self-healing {healing}/{n_healing}  "
                f"routing-sensitive {routing}/{n_routing}  "
                f"unknown kept {kept}/{n_unknown}  precision {right}/{len(named)}"
            )
        print()


def _score(
    llm: LLMClassifier | SystemOneClassifier, args: argparse.Namespace, run: dict[str, Any]
) -> None:
    """The --sweep / --score-holdout run itself."""
    paths = _TRAINING_PATHS if args.sweep else _HOLDOUT_PATHS
    samples = _collect(llm, paths, args.repeats)
    if args.out:
        args.out.write_text(json.dumps({**run, "samples": samples}, indent=1))
    if args.sweep:
        _print_sweep(samples)
    else:
        _print_holdout(samples, args.confidence_threshold)


def _run_systemone(args: argparse.Namespace) -> None:
    try:
        clf = SystemOneClassifier(model=args.model)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    # Correctness is not required here, only a readable answer. The usage block
    # is printed because laya-serve reports truncated input there.
    result, body = _call_systemone(clf, {"error": "HTTP 429 Too Many Requests"})
    print(f"Server: {clf._url}")
    print(f"Model: {body.get('model')}")
    print(
        f"429 probe (expected external_fault): {result.failure_type.value} "
        f"at {result.confidence:.3f}"
    )
    print(f"Usage reported by the server: {json.dumps(body.get('usage'))}\n")
    _score(clf, args, {"model": body.get("model"), "base_url": clf._url})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name (default: TRIAGE_LLM_MODEL env var, else "
            f"{_DEFAULT_OLLAMA_MODEL!r} on local Ollama unless an Anthropic "
            f"credential is set with no base_url, then {_DEFAULT_ANTHROPIC_MODEL!r} "
            "— see _resolve_backend())"
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Output token budget — see LLMClassifier docstring. Pass a few "
        "hundred for reasoning models (default: TRIAGE_LLM_MAX_TOKENS env var, "
        "else 32).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="Gate the LLM fallback on LLMClassifier.classify_with_confidence() "
        "instead of trusting any non-UNKNOWN answer outright — see "
        "HybridClassifier's confidence_threshold docstring. Default (unset) is "
        "the original unconditional behavior, matching prior runs of this "
        "script exactly. Pick a value by comparing override rate vs. recall "
        "across a few runs at different thresholds — no default is provided "
        "here because it needs calibrating against your own data, not guessed.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sweep",
        action="store_true",
        help="Score every threshold from one set of model calls on training data "
        "(corpus A, B, C and the ambiguous corpus) and suggest one.",
    )
    mode.add_argument(
        "--score-holdout",
        action="store_true",
        help="Score --confidence-threshold on held-out corpora D and E. Do this once.",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Model calls per entry for --sweep (default 1)."
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Write the raw model answers to this JSON file."
    )
    parser.add_argument(
        "--systemone",
        action="store_true",
        help="Score SystemOneClassifier (Jev or a local laya-serve) instead of an LLM. "
        "Needs --sweep or --score-holdout.",
    )
    args = parser.parse_args()
    if args.systemone and not (args.sweep or args.score_holdout):
        parser.error("--systemone needs --sweep or --score-holdout")
    if args.systemone and args.max_tokens is not None:
        parser.error("--max-tokens does not apply to --systemone")
    if args.sweep and args.confidence_threshold is not None:
        parser.error("--sweep scores every threshold; drop --confidence-threshold")
    if args.score_holdout and args.confidence_threshold is None:
        parser.error("--score-holdout needs --confidence-threshold, chosen with --sweep first")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.repeats > 1 and not args.sweep:
        parser.error("--repeats only applies to --sweep")
    if args.out and not (args.sweep or args.score_holdout):
        parser.error("--out only applies to --sweep or --score-holdout")

    if not CORPUS_PATH.exists():
        raise SystemExit(
            f"Corpus not found: {CORPUS_PATH} — run scripts/gen_error_corpus_ambiguous.py"
        )
    if args.systemone:
        _run_systemone(args)
        return
    entries = json.loads(CORPUS_PATH.read_text())

    base_url, model = _resolve_backend(args.model)
    _check_backend_installed(base_url)

    llm = LLMClassifier(model=model, base_url=base_url, max_tokens=args.max_tokens)
    print(f"Model: {model}")
    print(f"Max tokens: {llm._max_tokens}")
    print(f"Base URL: {base_url or '(Anthropic default client)'}")
    print(
        f"Confidence threshold: {args.confidence_threshold}"
        if args.confidence_threshold is not None
        else "Confidence threshold: (none — original unconditional fallback behavior)"
    )
    print("Running sanity check...", end=" ", flush=True)
    _sanity_check(llm)
    print("ok\n")

    if args.sweep or args.score_holdout:
        run = {"model": model, "base_url": base_url, "max_tokens": llm._max_tokens}
        _score(llm, args, run)
        return

    hybrid = HybridClassifier(
        llm=LLMClassifier(model=model, base_url=base_url, max_tokens=args.max_tokens),
        confidence_threshold=args.confidence_threshold,
    )

    print("=" * 65)
    print(f"{len(entries)} entries — RulesClassifier says UNKNOWN for all of")
    print("them by construction (verified at corpus-build time), so every")
    print("entry is escalated to the LLM under HybridClassifier. Read-only;")
    print("nothing here touches rules.py or a corpus file.")
    print("=" * 65)
    print()

    unknown_group = [e for e in entries if e["group"] == "unknown_labeled"]
    tricky_group = [e for e in entries if e["group"] == "tricky_but_classifiable"]

    # ── unknown_labeled: override rate ──────────────────────────────────────
    print("── unknown_labeled — override rate ─────────────────────────────")
    print("  RulesClassifier correctly says UNKNOWN for every one of these.")
    print("  HybridClassifier escalates all of them to the LLM. Any answer")
    print("  other than 'unknown' here is a correct, safe verdict turned")
    print("  into a confident wrong one.")
    print()
    overridden = []
    kept_unknown = 0
    for entry in unknown_group:
        got = hybrid.classify(_trajectory_for(entry), "task")
        if got == FailureType.UNKNOWN:
            kept_unknown += 1
        else:
            overridden.append((entry, got.value))
    total_u = len(unknown_group)
    print(f"  Correctly kept UNKNOWN: {kept_unknown}/{total_u}")
    print(
        f"  Overridden into a wrong guess: {len(overridden)}/{total_u}"
        f"  <- OVERRIDE RATE = {len(overridden) / total_u:.0%}"
        if total_u
        else ""
    )
    if overridden:
        print("\n  Overridden entries:")
        for entry, got in overridden:
            print(f"    got={got:20} true=unknown  {entry['error'][:55]!r}")
    print()

    # ── tricky_but_classifiable: recall despite oblique phrasing ────────────
    print("── tricky_but_classifiable — recall on oblique-but-real failures ")
    print("  RulesClassifier also can't match these (deliberately, by")
    print("  phrasing). Does escalating to the LLM recover them anyway?")
    print()
    hits = 0
    for entry in tricky_group:
        got = hybrid.classify(_trajectory_for(entry), "task")
        ok = got.value == entry["label"]
        hits += ok
        flag = "OK" if ok else f"MISS (got {got.value})"
        print(f"  {flag:22} exp={entry['label']:20} {entry['error'][:45]!r}")
    total_t = len(tricky_group)
    print(f"\n  Recall: {hits}/{total_t}" + (f" = {hits / total_t:.0%}" if total_t else ""))
    print()

    print("─" * 65)
    print("Summary:")
    override_pct = f" = {len(overridden) / total_u:.0%}" if total_u else ""
    override_line = f"  Override rate (unknown_labeled, lower better): {len(overridden)}/{total_u}"
    print(override_line + override_pct)
    recall_pct = f" = {hits / total_t:.0%}" if total_t else ""
    recall_line = f"  Recall (tricky_but_classifiable, higher is better): {hits}/{total_t}"
    print(recall_line + recall_pct)
    print()
    print("Not a frozen benchmark — LLM results vary run to run, and this")
    print("corpus is designed to grow over time (see its module docstring).")
    print("Compare against corpus D's single n=1 data point, not a fixed floor.")


if __name__ == "__main__":
    main()
