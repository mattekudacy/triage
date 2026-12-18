"""
scripts/gen_error_corpus_f.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generate tests/data/error_corpus_f.json — corpus F: real gRPC errors, each
carrying its gRPC status code in ``metadata["grpc_status"]``.

The question (ROADMAP.md, "Corpus F"; docs/known-limitations.md, "Corpus F
scoping"): corpus E found that a structural code helps where a spec fixes its
meaning (JSON-RPC -32601/-32700) and does nothing where vendors reuse HTTP
codes loosely (404/400/422). gRPC is another spec-backed protocol whose status
codes are defined by gRPC itself. Does the JSON-RPC result generalize?

THIS CORPUS IS FROZEN FROM THE MOMENT IT IS COMMITTED AND HAS NOT BEEN SCORED.
``RulesClassifier`` does not read ``grpc_status`` yet, so scoring it today would
only measure message-text patterns. The mapping hypothesis was written down
BEFORE any scoring, in docs/known-limitations.md's "Corpus F scoping". Do not
edit entries, or tune rules.py against them, after seeing a score; the one
allowed scoring pass comes after a mapping is built from the gRPC spec alone.

HONEST SIZE: 9 entries, only 3 of them routing-sensitive (wrong_tool_called,
schema_mismatch). That is too few for a recall claim — corpus E had 9
routing-sensitive entries and its result was already described as thin. More
entries should be added to the same sourcing standard before the scoring pass.
Candidates seen but not used: grpc/grpc-java#7263 ("UNIMPLEMENTED: Method not
found!") and apache/dubbo#16606 were not read in full (the fetch service was
rate-limited), triton-inference-server/server#6030 (INVALID_ARGUMENT) was only
seen as a summary, so its exact message could not be transcribed, and Gemini
429/RESOURCE_EXHAUSTED reports were skipped because Google's SDKs already appear
in corpora B and C.

Vendor overlap with corpora A-E, stated rather than hidden: NVIDIA (NIM REST docs
in E; Riva and NeMo Guardrails here, a different product and protocol) and
Google (Vertex/GenAI docs in B and C; Cloud client libraries here). Every source
repository and issue below is new.

Three entries are deliberate adversarial cases, the gRPC counterpart of corpus
E's -32600 entry: the gRPC code suggests a type but the reported cause says a
retry or a different tool would not have helped, so the label is "unknown":
  - UNIMPLEMENTED on an API that was behind an allow list (googleapis#7591)
  - RESOURCE_EXHAUSTED because a message was too large (milvus#21781)
  - PERMISSION_DENIED because a project name was used instead of an ID
    (python-secret-manager#22)
Their labels are judgement calls and each entry's notes say so.

Each entry's error text is transcribed from the cited issue; where an issue
printed several lines the fields are joined with a tab. No quote was invented.

Run:
    PYTHONPATH=. python scripts/gen_error_corpus_f.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUTPUT_PATH = Path("tests/data/error_corpus_f.json")


def _entry(
    label: str,
    exc_type: str | None,
    error: str,
    source: str,
    url: str,
    grpc_status: int,
    notes: str,
) -> dict[str, Any]:
    return {
        "exception_type": exc_type,
        "error": error,
        "label": label,
        "provenance": f"transcribed:{source}",
        "source_url": url,
        "metadata": {"grpc_status": grpc_status},
        "notes": notes,
    }


def build_corpus() -> list[dict[str, Any]]:
    return [
        # ── wrong_tool_called: UNIMPLEMENTED (12), "method does not exist" ──────
        _entry(
            "wrong_tool_called",
            "_InactiveRpcError",
            'status = StatusCode.UNIMPLEMENTED\tdetails = "Method not found!"',
            "nvidia-riva-python-clients-issue-59",
            "https://github.com/nvidia-riva/python-clients/issues/59",
            12,
            "asr offline_recognize reached stub.Recognize on a server that did not "
            "serve it. The issue gives no maintainer answer; the label rests on "
            "what UNIMPLEMENTED means (a method the service does not provide).",
        ),
        _entry(
            "wrong_tool_called",
            "_InactiveRpcError",
            'status = StatusCode.UNIMPLEMENTED\tdetails = "Method not found: '
            'google.logging.v2.ConfigServiceV2/CreateSink"',
            "floci-io-floci-gcp-issue-158",
            "https://github.com/floci-io/floci-gcp/issues/158",
            12,
            "create_sink against a GCP emulator that implements WriteLogEntries "
            "and ListLogEntries but not ConfigServiceV2.",
        ),
        # ── unknown (adversarial): code suggests a type, cause says otherwise ───
        _entry(
            "unknown",
            "MethodNotImplemented",
            "google.api_core.exceptions.MethodNotImplemented: 501 Method not found.",
            "googleapis-google-cloud-python-issue-7591",
            "https://github.com/googleapis/google-cloud-python/issues/7591",
            12,
            "ADVERSARIAL. UNIMPLEMENTED, but per the maintainer the v1 endpoint was "
            "behind an allow list that was later removed, and retrying later worked. "
            "A different tool would not have helped; a retry would eventually. "
            "Label 'unknown' is a judgement call.",
        ),
        _entry(
            "unknown",
            "_InactiveRpcError",
            "status = StatusCode.RESOURCE_EXHAUSTED\tdetails = "
            '"grpc: received message larger than max (102533581 vs. 67108864)"',
            "milvus-io-milvus-issue-21781",
            "https://github.com/milvus-io/milvus/issues/21781",
            8,
            "ADVERSARIAL. RESOURCE_EXHAUSTED because one insert batch exceeded the "
            "64 MB message limit. Backing off and retrying the same batch cannot "
            "work, so 'external_fault' would be the wrong recovery. Nearest "
            "taxonomy member is arguably context_overflow; 'unknown' chosen. "
            "Judgement call.",
        ),
        _entry(
            "unknown",
            "PermissionDenied",
            "google.api_core.exceptions.PermissionDenied: 403 Permission denied on "
            "resource project <MY GCP PROJECT NAME>.",
            "googleapis-python-secret-manager-issue-22",
            "https://github.com/googleapis/python-secret-manager/issues/22",
            7,
            "ADVERSARIAL. PERMISSION_DENIED because the reporter passed a project "
            "name instead of a project ID (their own words). No strategy fits; "
            "escalate is right.",
        ),
        # ── external_fault: UNAVAILABLE (14), "transient, retry with backoff" ───
        _entry(
            "external_fault",
            "_InactiveRpcError",
            'status = StatusCode.UNAVAILABLE\tdetails = "failed to connect to all addresses"',
            "tensorflow-serving-issue-1770",
            "https://github.com/tensorflow/serving/issues/1770",
            14,
            "GetModelMetadata over an insecure channel to 0.0.0.0:8500. The "
            "reporter's cause: only the REST port 8501 was published from their "
            "container. So a retry would not have helped in this instance, but the "
            "error as the client sees it is what UNAVAILABLE describes.",
        ),
        _entry(
            "external_fault",
            None,
            "[StatusCode.UNAVAILABLE] failed to connect to all addresses; last "
            "error: UNAVAILABLE: ipv4:0.0.0.0:8010: Socket closed",
            "nvidia-nemo-guardrails-issue-272",
            "https://github.com/NVIDIA-NeMo/Guardrails/issues/272",
            14,
            "load_model calling is_model_ready on a Triton gRPC client. No cause "
            "or answer is given on the page.",
        ),
        # ── timeout: DEADLINE_EXCEEDED (4) ──────────────────────────────────────
        _entry(
            "timeout",
            None,
            "google tts deadline exceeded: 504 Deadline Exceeded",
            "livekit-agents-issue-2322",
            "https://github.com/livekit/agents/issues/2322",
            4,
            "First Google TTS call over gRPC streaming. The text already contains "
            "'deadline exceeded', so the existing TIMEOUT pattern matches it and "
            "this entry cannot show a structural gain; it is here as a control.",
        ),
        # ── schema_mismatch: INVALID_ARGUMENT (3) ───────────────────────────────
        _entry(
            "schema_mismatch",
            None,
            'Status(StatusCode="InvalidArgument", Detail="Wrong input: Vector '
            'dimension error: expected dim: 3072, got 0")',
            "microsoft-semantic-kernel-issue-13587",
            "https://github.com/microsoft/semantic-kernel/issues/13587",
            3,
            "UpsertAsync to Qdrant 1.17 with an empty vector (the connector read a "
            "deprecated field). A malformed argument, so schema_mismatch. INVALID_"
            "ARGUMENT is also what a wrong tool name can produce, so the code alone "
            "cannot be the whole signal.",
        ),
    ]


def main() -> None:
    corpus = build_corpus()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(corpus, indent=2) + "\n")
    print(f"Wrote {len(corpus)} entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
