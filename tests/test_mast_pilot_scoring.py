"""Negatives corpus shape and the scorer's counting, with no model calls."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_NEGATIVES = _ROOT / "tests" / "data" / "mast_pilot_negatives.json"
_SPEC = importlib.util.spec_from_file_location(
    "mast_mode_pilot_accuracy", _ROOT / "scripts" / "mast_mode_pilot_accuracy.py"
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_every_negative_is_cited_and_labeled_none() -> None:
    required = {"task", "steps", "provenance", "source_url", "quote", "notes"}
    entries = json.loads(_NEGATIVES.read_text())
    assert entries
    for entry in entries:
        assert not required - entry.keys()
        assert entry["mast_mode"] == "none"
        assert entry["source_url"].startswith("https://github.com/")


def test_negatives_do_not_repeat_a_positive_source() -> None:
    positives = json.loads((_ROOT / "tests/data/mast_pilot_corpus.json").read_text())
    negatives = json.loads(_NEGATIVES.read_text())
    assert {e["source_url"] for e in positives}.isdisjoint(e["source_url"] for e in negatives)


def test_score_pilot_counts_hits_false_positives_and_repeats() -> None:
    pos = [{"provenance": "p", "mast_mode": "2.5"}, {"provenance": "q", "mast_mode": "1.4"}]
    neg = [{"provenance": "n", "mast_mode": "none"}]
    answers = {"p": ["2.5", "2.4", "2.5"], "q": ["2.4"] * 3, "n": ["none", "2.5", "none"]}
    seen: dict[str, int] = {}

    def classify(entry: dict[str, str]) -> str:
        i = seen.get(entry["provenance"], 0)
        seen[entry["provenance"]] = i + 1
        return answers[entry["provenance"]][i]

    r = _MOD.score_pilot(classify, pos, neg, repeats=3)
    assert r["hits"]["2.5"] == 2 and r["totals"]["2.5"] == 3
    assert r["hits"]["1.4"] == 0 and r["totals"]["1.4"] == 3
    assert r["false_positives"] == 1 and r["negative_asks"] == 3
    assert r["per_entry"]["p"] == {"2.5": 2, "2.4": 1}


def test_format_report_prints_every_section_from_a_stub_model() -> None:
    pos = [
        {"provenance": "p", "mast_mode": "2.5", "steps": []},
        {"provenance": "q", "mast_mode": "1.4", "steps": []},
    ]
    neg = [{"provenance": "n", "mast_mode": "none", "steps": []}]
    amb = [{"provenance": "a", "ambiguous_with": "2.5", "steps": []}]
    answers = {"p": "2.5", "q": "2.4", "n": "2.5"}
    result = _MOD.score_pilot(lambda e: answers[e["provenance"]], pos, neg, repeats=2)
    text = _MOD.format_report(result, pos, neg, amb, {"a": "2.5"}, repeats=2)
    assert "2.5 Ignored Other Agent's Input: 2/2" in text
    assert "1.4 Loss of Conversation History: 0/2" in text
    assert "2.4 Information Withholding: no scorable entries" in text
    assert "true=1.4   q  ->  2.4: 2" in text
    assert "wrong answers: 2/2" in text
    assert "model said '2.5'" in text


def test_score_pilot_result_is_json_serializable() -> None:
    """--out writes this dict with json.dumps."""
    pos = [{"provenance": "p", "mast_mode": "2.5"}]
    result = _MOD.score_pilot(lambda e: "2.5", pos, [], repeats=1)
    assert json.loads(json.dumps(result))["hits"]["2.5"] == 1
