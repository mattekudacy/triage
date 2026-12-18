# Feedback and corrections

When the classifier gets a failure wrong, record the right answer. The saved corrections feed
`coverage_report()` (how often each type is misclassified) and `RulesClassifier.fit()`, and
`calibrate_threshold()` (a suggested `HybridClassifier` threshold).

```python
from triage import record_correction
from triage.taxonomy import FailureType

# ctx is the FailureContext from a failed run, e.g. exc.context
record_correction(ctx, FailureType.EXTERNAL_FAULT, store_path="corrections.jsonl")
```

!!! note "What is written to disk"
    Each step is saved with what the classifiers read: action, tool name, error text, exception
    type, agent id, the `http_status` / `json_rpc_code` metadata codes, and the first 201
    characters of `llm_output`. `tool_input` is saved only as a SHA-256 hash, which is enough to
    tell whether two calls were identical. The file holds your task and error text, so treat it
    like a log file. Entries written by older versions lack these fields; `calibrate_threshold()`
    skips them and counts them as `n_legacy`.

## record_correction

::: triage.feedback.record_correction

## load_corrections

::: triage.feedback.load_corrections

!!! warning "A missing file is not an error"
    `load_corrections()` returns an empty list when the path does not exist, so a mistyped
    path looks the same as "nothing recorded yet". Check with `wc -l corrections.jsonl`.

## coverage_report

::: triage.feedback.coverage_report

## Correction

::: triage.feedback.Correction

## Calibrating a threshold

`calibrate_threshold()` is documented under [Classifiers](classifiers.md#calibrate_threshold). It
needs at least `min_per_group` (default 10) saved failures labeled `unknown` and 10 labeled
otherwise, among those the rules classifier leaves `UNKNOWN`.

To try it without real corrections, `scripts/make_demo_corrections.py` writes 93 from the training
corpora. That is a check that the pipeline runs, not a measurement: only 4 of those are answerable
failures that reach the model, so pass `min_per_group=4`, and do not act on the value it suggests.

```bash
PYTHONPATH=. python scripts/make_demo_corrections.py demo_corrections.jsonl
```
