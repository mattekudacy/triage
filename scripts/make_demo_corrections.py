"""
scripts/make_demo_corrections.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Write a ``corrections.jsonl`` from the repo's *training* corpora (A, B, C and
the ambiguous corpus) so ``calibrate_threshold()`` can be tried end to end
without real user traffic.

This is a plumbing check, NOT a measurement. The labels come from corpora that
``rules.py`` was tuned against, and only 4 answerable entries are ones
RulesClassifier leaves UNKNOWN (the rest never reach the model), so the default
``min_per_group=10`` will correctly refuse to suggest a value. Pass
``min_per_group=4`` to see the full pipeline run, and do not act on the result.
Held-out corpora D and E are never read.

    PYTHONPATH=. python scripts/make_demo_corrections.py demo_corrections.jsonl

    python -c 'import asyncio; from triage import calibrate_threshold; \\
from triage.classifier.llm import LLMClassifier; \\
llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2"); \\
print(asyncio.run(calibrate_threshold(llm, "demo_corrections.jsonl", min_per_group=4)))'
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from triage.feedback import record_correction
from triage.taxonomy import FailureContext, FailureType, Step

_PATHS = [Path(f"tests/data/error_corpus_{n}.json") for n in ("a", "b", "c", "ambiguous")]


def write_demo_corrections(store_path: str) -> int:
    """Append one correction per training-corpus entry; return how many."""
    n = 0
    for path in _PATHS:
        for entry in json.loads(path.read_text()):
            step = Step(
                index=0,
                action="test",
                error=entry["error"],
                exception_type=entry.get("exception_type"),
                metadata=entry.get("metadata") or {},
            )
            ctx = FailureContext(
                failure_type=FailureType.UNKNOWN,
                trajectory=[step],
                critical_step_index=0,
                original_task="demo task",
            )
            record_correction(
                ctx, FailureType(entry["label"]), store_path=store_path, max_lines=None
            )
            n += 1
    return n


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: make_demo_corrections.py <output.jsonl>")
    out = Path(sys.argv[1])
    if out.exists():
        sys.exit(f"{out} already exists; refusing to append to it")
    print(f"wrote {write_demo_corrections(str(out))} corrections to {out}")


if __name__ == "__main__":
    main()
