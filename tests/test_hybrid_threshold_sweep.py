"""
Tests for the --sweep / --score-holdout modes of
scripts/hybrid_ambiguity_accuracy.py. No model is called: every "answer" below
is a stub, so nothing here measures anything.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from triage.classifier.llm import LLMClassifier
from triage.classifier.systemone import SystemOneClassifier

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "hybrid_ambiguity_accuracy.py"


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("hybrid_ambiguity_accuracy", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(_ROOT)  # corpus paths are relative to the repo root
    return module


def make_sample(label, predicted, confidence):
    return {
        "label": label,
        "error": "something odd",
        "rules": "unknown",
        "ungated": predicted,
        "predicted": predicted,
        "confidence": confidence,
        "malformed": False,
    }


def stub_llm(monkeypatch, reply="external_fault\n0.5"):
    llm = LLMClassifier(base_url="http://localhost:11434/v1", model="llama3.2")
    monkeypatch.setattr(llm, "_call_sync", lambda prompt, system_prompt="": reply)
    return llm


def test_choose_threshold_picks_middle_of_separating_gap(script):
    samples = [
        make_sample("unknown", "external_fault", 0.4),
        make_sample("timeout", "timeout", 0.9),
    ]
    chosen, _ = script._choose_threshold(samples)
    assert chosen == 0.65
    row = script._evaluate(samples, chosen)
    assert (row["kept"], row["recovered"]) == (1, 1)


def test_choose_threshold_none_when_confidence_does_not_separate(script):
    samples = [
        make_sample("unknown", "external_fault", 0.9),
        make_sample("timeout", "timeout", 0.9),
    ]
    assert script._choose_threshold(samples)[0] is None


def test_choose_threshold_none_without_answerable_samples(script):
    assert script._choose_threshold([make_sample("unknown", "external_fault", 0.4)])[0] is None


def test_choose_threshold_stays_inside_narrow_gap(script):
    samples = [
        make_sample("unknown", "external_fault", 0.9999),
        make_sample("timeout", "timeout", 1.0),
    ]
    chosen, _ = script._choose_threshold(samples)
    assert 0.9999 < chosen <= 1.0


def test_gate_matches_hybrid_boundary(script):
    sample = make_sample("timeout", "timeout", 0.7)
    assert script._gated(sample, 0.7) == "timeout"
    assert script._gated(sample, 0.701) == "unknown"


def test_sample_answered_by_rules_ignores_threshold(script):
    sample = {"label": "timeout", "error": "request timed out", "rules": "timeout"}
    assert script._gated(sample, 1.0) == "timeout"


def test_training_data_excludes_held_out_corpora(script):
    names = {path.name for path in script._TRAINING_PATHS}
    assert not names & {"error_corpus_d.json", "error_corpus_e.json"}
    assert {path.name for path in script._HOLDOUT_PATHS} == {
        "error_corpus_d.json",
        "error_corpus_e.json",
    }


def test_collect_calls_model_only_for_rules_unknown(script, monkeypatch):
    llm = stub_llm(monkeypatch)
    samples = script._collect(llm, script._TRAINING_PATHS, repeats=2)
    for sample in samples:
        assert ("confidence" in sample) == (sample["rules"] == "unknown")
    assert sum(s["corpus"] == "ambiguous" for s in samples) == 32


def test_failed_call_aborts_instead_of_scoring_as_unknown(script, monkeypatch):
    llm = stub_llm(monkeypatch)

    def boom(prompt, system_prompt=""):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(llm, "_call_sync", boom)
    with pytest.raises(SystemExit, match="nothing scored"):
        script._collect(llm, [script.CORPUS_PATH], repeats=1)


def test_empty_reply_aborts(script, monkeypatch):
    llm = stub_llm(monkeypatch, reply="")
    with pytest.raises(SystemExit, match="max-tokens"):
        script._collect(llm, [script.CORPUS_PATH], repeats=1)


@pytest.mark.parametrize(
    "raw,malformed",
    [
        ("timeout\n0.8", False),
        ("timeout", True),
        ("Category: timeout\n0.8", True),
        ("timeout\nvery sure", True),
    ],
)
def test_malformed_replies_are_flagged(script, raw, malformed):
    assert script._is_malformed(raw) is malformed


@pytest.mark.parametrize(
    "argv",
    [
        ["--score-holdout"],
        ["--sweep", "--confidence-threshold", "0.5"],
        ["--sweep", "--score-holdout"],
        ["--repeats", "3"],
        ["--sweep", "--repeats", "0"],
        ["--out", "x.json"],
    ],
)
def test_invalid_argument_combinations_rejected(script, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["script", *argv])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv", [["--sweep"], ["--score-holdout", "--confidence-threshold", "0.5"]]
)
def test_main_runs_end_to_end_with_stub_model(script, monkeypatch, tmp_path, capsys, argv):
    monkeypatch.setattr(script, "_check_backend_installed", lambda base_url: None)
    monkeypatch.setattr(script, "_sanity_check", lambda clf: None)
    monkeypatch.setattr(
        LLMClassifier,
        "_call_sync",
        lambda self, prompt, system_prompt="": "external_fault\n0.5",
    )
    out = tmp_path / "run.json"
    monkeypatch.setattr(sys, "argv", ["script", *argv, "--out", str(out)])
    script.main()
    assert json.loads(out.read_text())["samples"]
    printed = capsys.readouterr().out
    assert ("Corpus E" in printed) == (argv[0] == "--score-holdout")


def test_sanity_check_shows_the_underlying_error(script, monkeypatch):
    llm = stub_llm(monkeypatch)

    def boom(prompt, system_prompt=""):
        raise RuntimeError("model 'x' not found")

    monkeypatch.setattr(llm, "_call_sync", boom)
    with pytest.raises(SystemExit, match="RuntimeError: model 'x' not found"):
        script._sanity_check(llm)


def test_sanity_check_shows_a_wrong_reply(script, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        script._sanity_check(stub_llm(monkeypatch, reply="timeout"))
    assert "replied 'timeout'" in capsys.readouterr().err


def test_sanity_check_passes_on_expected_reply(script, monkeypatch):
    script._sanity_check(stub_llm(monkeypatch, reply="external_fault"))


def test_call_waits_out_a_per_minute_rate_limit(script, monkeypatch):
    class RateLimitError(Exception):
        pass

    waits: list[float] = []
    monkeypatch.setattr(script.time, "sleep", waits.append)
    llm = stub_llm(monkeypatch)

    def limited(prompt, system_prompt=""):
        if sum(waits) < 60:
            raise RateLimitError("slow down")
        return "timeout\n0.9"

    monkeypatch.setattr(llm, "_call_sync", limited)
    assert script._call(llm, {"error": "x"}, "system") == "timeout\n0.9"


def systemone_body(choice="external_fault", probability=0.5):
    return {
        "model": "stub",
        "answers": {"failure_type": {"choice": choice, "probabilities": {choice: probability}}},
        "usage": {},
    }


@pytest.mark.parametrize(
    "argv", [["--sweep"], ["--score-holdout", "--confidence-threshold", "0.5"]]
)
def test_systemone_runs_end_to_end_with_stub_server(script, monkeypatch, tmp_path, capsys, argv):
    monkeypatch.setenv("TRIAGE_SYSTEMONE_BASE_URL", "http://localhost:8000")
    monkeypatch.setattr(SystemOneClassifier, "_post", lambda self, payload: systemone_body())
    out = tmp_path / "run.json"
    monkeypatch.setattr(sys, "argv", ["script", "--systemone", *argv, "--out", str(out)])
    script.main()
    samples = json.loads(out.read_text())["samples"]
    assert {s["confidence"] for s in samples if "confidence" in s} == {0.5}
    printed = capsys.readouterr().out
    assert "Server: http://localhost:8000/v1/systemone" in printed
    assert ("Corpus E" in printed) == (argv[0] == "--score-holdout")


@pytest.mark.parametrize(
    "failure", [ConnectionError("unreachable"), None], ids=["error", "bad-body"]
)
def test_systemone_failure_aborts_instead_of_scoring_as_unknown(script, monkeypatch, failure):
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)

    def post(self, payload):
        if failure:
            raise failure
        return {"detail": "nope"}

    monkeypatch.setattr(SystemOneClassifier, "_post", post)
    clf = SystemOneClassifier(base_url="http://localhost:8000")
    with pytest.raises(SystemExit, match="nothing scored"):
        script._collect(clf, [script.CORPUS_PATH], repeats=1)


def test_systemone_off_taxonomy_choice_is_flagged(script, monkeypatch):
    monkeypatch.setattr(
        SystemOneClassifier, "_post", lambda self, payload: systemone_body("made_up")
    )
    clf = SystemOneClassifier(base_url="http://localhost:8000")
    sample = script._answer(clf, {"error": "x"})
    assert (sample["predicted"], sample["confidence"], sample["malformed"]) == ("unknown", 0, True)


@pytest.mark.parametrize("argv", [["--systemone"], ["--systemone", "--sweep", "--max-tokens", "5"]])
def test_systemone_invalid_arguments_rejected(script, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["script", *argv])
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert exc.value.code == 2
