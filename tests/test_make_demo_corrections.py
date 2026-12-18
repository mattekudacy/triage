"""The demo-corrections script writes replayable entries calibrate_threshold() accepts."""

import importlib.util
from pathlib import Path

from triage import calibrate_threshold
from triage.classifier.base import ClassificationResult
from triage.taxonomy import FailureType

_SPEC = importlib.util.spec_from_file_location(
    "make_demo_corrections", Path("scripts/make_demo_corrections.py")
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


class _Stub:
    def classify_with_confidence(self, trajectory, task):  # type: ignore[no-untyped-def]
        return ClassificationResult(FailureType.UNKNOWN, 0.9)


async def test_demo_corrections_are_all_replayable(tmp_path: Path) -> None:
    store = tmp_path / "c.jsonl"
    n = _MOD.write_demo_corrections(str(store))
    report = await calibrate_threshold(_Stub(), str(store), min_per_group=1)
    assert n > 0
    assert report.n_legacy == 0 and report.n_invalid == 0
    assert report.n_corrections == n
    assert report.n_unknown > 0 and report.n_answerable > 0
