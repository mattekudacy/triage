"""Structural guards for tests/data/error_corpus_f.json (gRPC status codes).

Zero API calls. These guard the corpus's shape and its frozen, unscored state,
not classifier accuracy: corpus F has not been scored and RulesClassifier does
not read ``grpc_status`` yet.
"""

from __future__ import annotations

import json
from pathlib import Path

from triage.taxonomy import FailureType

_DATA = Path(__file__).parent / "data"
_F = _DATA / "error_corpus_f.json"


def _entries() -> list[dict]:
    return json.loads(_F.read_text())


def test_every_entry_is_cited_and_typed() -> None:
    required = {"error", "label", "provenance", "source_url", "metadata", "notes"}
    valid = {t.value for t in FailureType}
    for e in _entries():
        assert not required - e.keys(), e["provenance"]
        assert e["label"] in valid, e["provenance"]
        assert e["source_url"].startswith("https://github.com/"), e["provenance"]
        assert e["provenance"].startswith("transcribed:")


def test_grpc_status_is_a_valid_code() -> None:
    for e in _entries():
        code = e["metadata"]["grpc_status"]
        assert isinstance(code, int) and 0 <= code <= 16, e["provenance"]


def test_sources_are_disjoint_from_corpora_a_to_e() -> None:
    f_urls = {e["source_url"] for e in _entries()}
    f_prov = {e["provenance"] for e in _entries()}
    for name in "abcde":
        for e in json.loads((_DATA / f"error_corpus_{name}.json").read_text()):
            assert e.get("source_url") not in f_urls
            assert e.get("provenance") not in f_prov


def test_provenances_are_unique() -> None:
    prov = [e["provenance"] for e in _entries()]
    assert len(prov) == len(set(prov))


def test_corpus_f_is_not_scored_by_the_accuracy_script_yet() -> None:
    """Scoring F is a deliberate, once-only step. When that step is taken, delete
    this test in the same change and say so in the PR."""
    script = (Path(__file__).parent.parent / "scripts" / "classifier_accuracy.py").read_text()
    assert "error_corpus_f" not in script
