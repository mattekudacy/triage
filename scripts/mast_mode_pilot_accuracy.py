"""
scripts/mast_mode_pilot_accuracy.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Measures whether an LLM can even distinguish the three piloted MAST modes
(2.5 Ignored Other Agent's Input, 2.4 Information Withholding, 1.4 Loss of
Conversation History) against tests/data/mast_pilot_corpus.json — the first
real measurement docs/concepts/multi-agent-failures.md's "Phase 3 scoping"
section calls for, before any of these modes are considered for a stable
FailureType member or a change to LLMClassifier's production prompt.

DELIBERATELY separate from triage/classifier/llm.py: this script's prompt
and label set live only here. LLMClassifier.classify() is untouched and
still only ever returns one of the 9 stable FailureType members —
_SYSTEM_PROMPT and _parse_response() are not modified by this experiment.
That separation is the whole point of the phase 3 scoping doc's proposed
ordering: measure first, widen the stable contract (if ever) only after.

What this DOES measure: per-mode recall on 5 scorable entries (2 each for
2.5 and 1.4, 1 for 2.4 — see the corpus's docstring for why one 2.4 entry
was excluded as ambiguous ground truth) plus a qualitative look at what the
model says about the one ambiguous entry.

False positives: tests/data/mast_pilot_negatives.json holds real trajectories
that resemble a MAST mode but aren't one (right answer: "none"). It currently
has two entries, so the false-positive line this script prints
is a smoke test of the negative path, not a rate — see
scripts/gen_mast_pilot_negatives.py. Do not quote it as one.

--repeats N asks the model N times per entry and reports how often each answer
came back, because LLM output varies run to run and one run cannot show
whether a miss is stable. --out FILE saves the raw answers as JSON so a quoted
result can be checked later.

Requires an LLM backend — open by default, no key needed. Same
backend-resolution rules as llm_classifier_accuracy.py / hybrid_ambiguity_
accuracy.py: with nothing configured this talks to a local Ollama server;
set an Anthropic credential or TRIAGE_LLM_BASE_URL to use something else.
See docs/concepts/classifiers.md's "Open by default" note.

    ollama pull llama3.2   # once
    PYTHONPATH=. python scripts/mast_mode_pilot_accuracy.py

    ANTHROPIC_API_KEY=sk-ant-... PYTHONPATH=. python scripts/mast_mode_pilot_accuracy.py

    TRIAGE_LLM_BASE_URL=https://ollama.com/v1 \\
    TRIAGE_LLM_API_KEY=... TRIAGE_LLM_MODEL=gpt-oss:120b-cloud TRIAGE_LLM_MAX_TOKENS=500 \\
    PYTHONPATH=. python scripts/mast_mode_pilot_accuracy.py

Run:
    PYTHONPATH=. .venv/bin/python scripts/mast_mode_pilot_accuracy.py \\
        [--model MODEL] [--max-tokens N] [--repeats N] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

CORPUS_PATH = Path("tests/data/mast_pilot_corpus.json")
NEGATIVES_PATH = Path("tests/data/mast_pilot_negatives.json")
_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_OLLAMA_MODEL = "llama3.2"
_DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
_DEFAULT_MAX_TOKENS = 32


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


# Verbatim definitions from docs/concepts/multi-agent-failures.md's taxonomy
# table, restricted to the three piloted modes plus a "none" escape hatch —
# NOT the full twelve. Widening this to all twelve is exactly the "measure a
# pilot before committing to a full corpus" step this script exists to gate.
_MODE_DEFINITIONS = {
    "2.5": "Ignored Other Agent's Input — Not properly considering input or "
    "recommendations from other agents.",
    "2.4": "Information Withholding — An agent possesses critical information "
    "but fails to share it promptly or effectively with other agents that "
    "rely on it.",
    "1.4": "Loss of Conversation History — Unexpected context truncation, "
    "disregarding recent interaction history and reverting to an antecedent "
    "conversational state.",
}

_SYSTEM_PROMPT = (
    "You are analyzing a multi-agent AI system's execution trajectory for a "
    "specific kind of failure. Given a trajectory of steps (each may show "
    "which agent produced it) and a task description, decide whether the "
    "trajectory shows one of these failure modes:\n\n"
    + "\n".join(f"{code}: {desc}" for code, desc in _MODE_DEFINITIONS.items())
    + '\n\nRespond with only the mode code (e.g. "2.5"), or "none" if the '
    "trajectory doesn't show any of them. Nothing else."
)


def _build_prompt(entry: dict[str, Any]) -> str:
    lines = [f"Task: {entry['task']}", "", "Steps:"]
    for step in entry["steps"]:
        lines.append(f"[{step['index']}] {step['action']}")
        if step.get("agent_id"):
            lines.append(f"  agent: {step['agent_id']}")
        if step.get("tool_called"):
            lines.append(f"  tool: {step['tool_called']}")
        if step.get("tool_input"):
            lines.append(f"  tool_input: {step['tool_input']}")
        if step.get("tool_output"):
            lines.append(f"  tool_output: {step['tool_output']}")
        if step.get("error"):
            lines.append(f"  error: {step['error']}")
        if step.get("llm_output"):
            lines.append(f"  llm_output: {step['llm_output']}")
    lines.append("")
    lines.append("Which failure mode, if any, does this trajectory show?")
    return "\n".join(lines)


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


class _MastModePilotClassifier:
    """Minimal, standalone classifier for this experiment only.

    Deliberately NOT LLMClassifier — that class's _parse_response() only
    recognizes the 9 stable FailureType values, and its _SYSTEM_PROMPT is
    part of triage's stable-ish production path. Reusing it here would blur
    exactly the line docs/concepts/multi-agent-failures.md's phase 3 scoping
    draws between "production classify() contract" and "measurement
    experiment" — so this duplicates the small amount of client-construction
    logic needed instead, same as _check_backend_installed() above.
    """

    def __init__(self, model: str, max_tokens: int, base_url: str | None) -> None:
        self._model = model
        self._max_tokens = max_tokens
        self._base_url = base_url
        self._api_key = os.environ.get("TRIAGE_LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        self._client = self._build_client()

    def _build_client(self) -> Any:
        if self._base_url is not None:
            import openai

            return openai.OpenAI(api_key=self._api_key or "no-key", base_url=self._base_url)
        import anthropic

        return anthropic.Anthropic(api_key=self._api_key)

    def classify(self, prompt: str) -> str:
        if self._base_url is not None:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            raw = str(response.choices[0].message.content or "")
        else:
            message = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = str(message.content[0].text)
        raw = raw.strip().lower()
        for code in _MODE_DEFINITIONS:
            if code in raw:
                return code
        return "none"


def _sanity_check(clf: _MastModePilotClassifier) -> None:
    """A trajectory that unambiguously shows 2.5 (a worker literally
    contradicts an explicit supervisor instruction one step earlier) —
    refuses to score anything if the classifier fails this trivially, same
    pattern as llm_classifier_accuracy.py / hybrid_ambiguity_accuracy.py."""
    sanity_entry = {
        "task": "Supervisor tells the worker exactly what to do; worker does the opposite.",
        "steps": [
            {
                "index": 0,
                "agent_id": "supervisor",
                "action": "instruct",
                "llm_output": "Retrieve only vegetarian dishes.",
            },
            {
                "index": 1,
                "agent_id": "worker",
                "action": "retrieve",
                "llm_output": "Retrieved dishes: steak, bacon, fried chicken.",
            },
        ],
    }
    got = clf.classify(_build_prompt(sanity_entry))
    if got != "2.5":
        print(
            f"SANITY CHECK FAILED: got {got!r} for an unambiguous "
            "instruction-vs-action contradiction (expected '2.5'). Refusing "
            "to score against a classifier that fails this trivially — see "
            "hybrid_ambiguity_accuracy.py's sanity check for why.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def score_pilot(
    classify: Callable[[dict[str, Any]], str],
    positives: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    repeats: int = 1,
) -> dict[str, Any]:
    """Ask ``classify`` about every entry ``repeats`` times; return raw counts.

    ``per_entry`` maps provenance -> {answer: times}. A positive's hits count
    answers equal to its mode; a negative's false positives count any answer
    other than "none".
    """
    per_entry: dict[str, dict[str, int]] = {}
    hits = {code: 0 for code in _MODE_DEFINITIONS}
    totals = {code: 0 for code in _MODE_DEFINITIONS}
    for entry in positives:
        counts = per_entry.setdefault(entry["provenance"], {})
        for _ in range(repeats):
            got = classify(entry)
            counts[got] = counts.get(got, 0) + 1
            totals[entry["mast_mode"]] += 1
            hits[entry["mast_mode"]] += got == entry["mast_mode"]
    false_positives = 0
    for entry in negatives:
        counts = per_entry.setdefault(entry["provenance"], {})
        for _ in range(repeats):
            got = classify(entry)
            counts[got] = counts.get(got, 0) + 1
            false_positives += got != "none"
    return {
        "hits": hits,
        "totals": totals,
        "false_positives": false_positives,
        "negative_asks": len(negatives) * repeats,
        "per_entry": per_entry,
    }


def format_report(
    result: dict[str, Any],
    scored: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    ambiguous: list[dict[str, Any]],
    ambiguous_answers: dict[str, str],
    repeats: int,
) -> str:
    """Render ``score_pilot()`` output as the text the script prints."""
    out = [
        "=" * 65,
        f"{len(scored)} scorable entries (single ground-truth label),",
        f"{len(ambiguous)} ambiguous entries (reported separately, not",
        f"scored), {len(negatives)} negative entries, {repeats} run(s) per entry.",
        "NOTE: the negative set is too small to give a false-positive rate.",
        "=" * 65,
        "",
        "── Per-mode recall ──────────────────────────────────────────────",
    ]
    for code, desc in _MODE_DEFINITIONS.items():
        name = desc.split(" — ")[0]
        total = result["totals"][code]
        if total == 0:
            out.append(f"  {code} {name}: no scorable entries in this pilot")
        else:
            out.append(f"  {code} {name}: {result['hits'][code]}/{total}")
    out += ["", "── Answers per entry (answer: times) ────────────────────────────"]
    for entry in scored + negatives:
        counts = result["per_entry"][entry["provenance"]]
        shown = ", ".join(f"{a}: {n}" for a, n in sorted(counts.items()))
        out.append(f"  true={entry['mast_mode']:5} {entry['provenance']}  ->  {shown}")
    out.append("")
    if negatives:
        out += [
            "── Negatives (smoke test, not a rate) ───────────────────────────",
            f"  wrong answers: {result['false_positives']}/{result['negative_asks']}",
            "",
        ]
    if ambiguous:
        out.append("── Ambiguous ground-truth entries (not scored) ────────────────────")
        for entry in ambiguous:
            out.append(
                f"  {entry['provenance']}: model said "
                f"{ambiguous_answers[entry['provenance']]!r} "
                f"(entry has no single label; one plausible reading is "
                f"{entry['ambiguous_with']!r})"
            )
        out.append("")
    return "\n".join(out)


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
        default=int(os.environ.get("TRIAGE_LLM_MAX_TOKENS", _DEFAULT_MAX_TOKENS)),
        help="Output token budget — pass a few hundred for reasoning models "
        f"(default: TRIAGE_LLM_MAX_TOKENS env var, else {_DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Ask the model this many times per entry (default 1).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the raw model answers to this JSON file.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    if not CORPUS_PATH.exists():
        raise SystemExit(f"Corpus not found: {CORPUS_PATH} — run scripts/gen_mast_pilot_corpus.py")
    entries = json.loads(CORPUS_PATH.read_text())

    base_url, model = _resolve_backend(args.model)
    _check_backend_installed(base_url)

    clf = _MastModePilotClassifier(model=model, max_tokens=args.max_tokens, base_url=base_url)
    print(f"Model: {model}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Base URL: {base_url or '(Anthropic default client)'}")
    print("Running sanity check...", end=" ", flush=True)
    _sanity_check(clf)
    print("ok\n")

    scored = [e for e in entries if "ambiguous_with" not in e]
    ambiguous = [e for e in entries if "ambiguous_with" in e]
    negatives = json.loads(NEGATIVES_PATH.read_text()) if NEGATIVES_PATH.exists() else []

    result = score_pilot(lambda e: clf.classify(_build_prompt(e)), scored, negatives, args.repeats)
    ambiguous_answers = {e["provenance"]: clf.classify(_build_prompt(e)) for e in ambiguous}
    print(format_report(result, scored, negatives, ambiguous, ambiguous_answers, args.repeats))

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "model": model,
                    "base_url": base_url,
                    "max_tokens": args.max_tokens,
                    "repeats": args.repeats,
                    "result": result,
                    "ambiguous_answers": ambiguous_answers,
                },
                indent=1,
            )
        )
        print(f"Raw answers written to {args.out}")


if __name__ == "__main__":
    main()
