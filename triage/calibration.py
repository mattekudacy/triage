"""
triage.calibration
~~~~~~~~~~~~~~~~~~
Suggest a ``HybridClassifier(confidence_threshold=...)`` value from the
corrections saved by ``record_correction()``.

Usage::

    from triage import calibrate_threshold
    from triage.classifier.llm import LLMClassifier

    llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2")
    report = await calibrate_threshold(llm, "corrections.jsonl")
    print(report.threshold, report.n_unknown, report.n_answerable)

Nothing is applied automatically: read the report, then pass the value to
``HybridClassifier`` yourself if the trade-off suits you.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import anyio

from triage.classifier.base import ClassificationResult
from triage.classifier.rules import RulesClassifier
from triage.feedback import (
    Correction,
    _is_replayable,
    _trajectory_from_correction,
    load_corrections,
)
from triage.taxonomy import FailureType


@dataclass(frozen=True)
class ThresholdScore:
    """What ``HybridClassifier`` would have answered at one threshold.

    ``kept`` of ``n_unknown`` failures labeled ``unknown`` stay ``UNKNOWN``;
    ``recovered`` of ``n_answerable`` other failures get their labeled type.
    ``score`` is the mean of those two shares, or 0.0 if either group is empty.
    """

    threshold: float
    kept: int
    n_unknown: int
    recovered: int
    n_answerable: int
    score: float


@dataclass(frozen=True)
class ThresholdCalibration:
    """Result of ``calibrate_threshold()``.

    ``threshold`` is ``None`` when the data does not support one; ``reason``
    then says why. ``rows`` has one entry per distinct behaviour. The counts in
    ``rows`` are measured on the same corrections the threshold was chosen
    from, so expect new failures to do somewhat worse.

    ``n_unknown`` and ``n_answerable`` are the corrections that were scored.
    Every other correction is counted under one of the ``n_*`` skip reasons.
    """

    threshold: float | None
    reason: str | None
    rows: tuple[ThresholdScore, ...]
    n_corrections: int
    n_unknown: int
    n_answerable: int
    n_legacy: int
    """Written before summaries carried enough to classify them again."""
    n_invalid: int
    """``expected_type`` is not a ``FailureType`` value."""
    n_duplicates: int
    n_resolved_by_rules: int
    """``RulesClassifier`` answers these, so no threshold changes them."""
    n_no_answer: int
    """``UNKNOWN`` at confidence 0.0, which is also what a failed call returns."""


def _select_threshold(
    confidences: Iterable[float], score_at: Callable[[float], float]
) -> tuple[float | None, list[float]]:
    """Return (suggested threshold, the thresholds that behave differently).

    The gate is ``confidence >= threshold``, so every threshold in (previous
    observed confidence, p] behaves like p. Take the widest run of best-scoring
    intervals and suggest its midpoint, to leave margin on both sides. Returns
    None when nothing beats 0.5, which refusing every answer already scores.
    """
    points = sorted({0.0, 1.0} | set(confidences))
    scores = [score_at(p) for p in points]
    best = max(scores)
    if best <= 0.5:
        return None, points
    runs: list[tuple[float, float]] = []
    previous_best = False
    for i, score in enumerate(scores):
        is_best = score == best
        if is_best:
            low = runs.pop()[0] if previous_best else (points[i - 1] if i else 0.0)
            runs.append((low, points[i]))
        previous_best = is_best
    low, high = max(runs, key=lambda run: (run[1] - run[0], run[1]))
    middle = round((low + high) / 2, 3)
    return (middle if low < middle <= high else high), points


def _score_at(
    answers: list[tuple[FailureType, FailureType, float]], threshold: float
) -> ThresholdScore:
    """``answers`` holds (labeled type, model's type, model's confidence)."""
    kept = n_unknown = recovered = n_answerable = 0
    for expected, predicted, confidence in answers:
        # The same gate HybridClassifier applies.
        got = FailureType.UNKNOWN if confidence < threshold else predicted
        if expected is FailureType.UNKNOWN:
            n_unknown += 1
            kept += got is expected
        else:
            n_answerable += 1
            recovered += got is expected
    score = (kept / n_unknown + recovered / n_answerable) / 2 if n_unknown and n_answerable else 0.0
    return ThresholdScore(threshold, kept, n_unknown, recovered, n_answerable, score)


async def calibrate_threshold(
    classifier: Any,
    corrections: list[Correction] | str = "corrections.jsonl",
    *,
    min_per_group: int = 10,
) -> ThresholdCalibration:
    """Ask ``classifier`` about each recorded failure and suggest a threshold.

    Parameters
    ----------
    classifier:
        The classifier you would wrap in ``HybridClassifier``: it must define
        ``aclassify_with_confidence()`` or ``classify_with_confidence()``
        (``LLMClassifier`` and ``SystemOneClassifier`` do). It is called once,
        sequentially, per correction that ``RulesClassifier`` cannot answer.
    corrections:
        A list from ``load_corrections()``, or the path to read it from. A path
        does not include the rotated ``<path>.1`` file.
    min_per_group:
        No threshold is suggested unless at least this many scored corrections
        are labeled ``unknown``, and at least this many are labeled something
        else. A floor against noise, not a guarantee of significance.

    Corrections usually record mistakes only. Calibrating on those alone
    understates how often the model is right and pushes the threshold up, so
    record a sample of correct classifications too.

    Raises ``TypeError`` if ``classifier`` cannot report confidence.
    """
    afn = getattr(classifier, "aclassify_with_confidence", None)
    fn = getattr(classifier, "classify_with_confidence", None)
    if afn is None and fn is None:
        raise TypeError(
            f"{type(classifier).__name__} defines neither aclassify_with_confidence() "
            "nor classify_with_confidence()"
        )
    if isinstance(corrections, str):
        corrections = load_corrections(corrections)

    rules = RulesClassifier()
    seen: set[str] = set()
    answers: list[tuple[FailureType, FailureType, float]] = []
    n_legacy = n_invalid = n_duplicates = n_resolved_by_rules = n_no_answer = 0

    for correction in corrections:
        if not _is_replayable(correction):
            n_legacy += 1
            continue
        try:
            expected = FailureType(correction.expected_type)
        except ValueError:
            n_invalid += 1
            continue
        # One failure recorded many times is still one example.
        key = json.dumps(
            [
                correction.task,
                [{**s, "index": None} for s in correction.steps_summary],
                expected.value,
            ],
            sort_keys=True,
        )
        if key in seen:
            n_duplicates += 1
            continue
        seen.add(key)
        trajectory = _trajectory_from_correction(correction)
        if rules.classify(trajectory, correction.task) is not FailureType.UNKNOWN:
            n_resolved_by_rules += 1
            continue
        result: ClassificationResult
        if afn is not None:
            result = await afn(trajectory, correction.task)
        else:
            assert fn is not None  # checked above
            result = await anyio.to_thread.run_sync(fn, trajectory, correction.task)
        if result.failure_type is FailureType.UNKNOWN and result.confidence == 0.0:
            n_no_answer += 1
            continue
        answers.append((expected, result.failure_type, result.confidence))

    chosen, points = _select_threshold(
        (confidence for _, _, confidence in answers), lambda t: _score_at(answers, t).score
    )
    n_unknown = sum(expected is FailureType.UNKNOWN for expected, _, _ in answers)
    n_answerable = len(answers) - n_unknown

    reason = None
    if min(n_unknown, n_answerable) < max(min_per_group, 1):
        chosen = None
        reason = (
            f"too few scored corrections: {n_unknown} labeled unknown and "
            f"{n_answerable} labeled otherwise, need {max(min_per_group, 1)} of each"
        )
        if n_no_answer:
            reason += f" ({n_no_answer} got no answer — check the classifier's backend)"
    elif chosen is None:
        reason = "no threshold scores better than refusing every answer"

    return ThresholdCalibration(
        threshold=chosen,
        reason=reason,
        rows=tuple(_score_at(answers, p) for p in points),
        n_corrections=len(corrections),
        n_unknown=n_unknown,
        n_answerable=n_answerable,
        n_legacy=n_legacy,
        n_invalid=n_invalid,
        n_duplicates=n_duplicates,
        n_resolved_by_rules=n_resolved_by_rules,
        n_no_answer=n_no_answer,
    )
