"""
tests/test_classifier_systemone.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Tests for SystemOneClassifier against a real HTTP server on localhost that
replies with scripted responses. No Jev or Laya model is involved.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import triage
from triage.classifier.base import Classifier
from triage.classifier.hybrid import HybridClassifier
from triage.classifier.systemone import SystemOneClassifier
from triage.taxonomy import FailureType, Step
from triage.trajectory import Trajectory


def make_step(index: int = 0, error: str | None = "boom", **kwargs: Any) -> Step:
    return Step(index=index, action=f"step {index}", error=error, **kwargs)


def traj(*steps: Step) -> Trajectory:
    t = Trajectory()
    for s in steps or (make_step(),):
        t.append(s)
    return t


def answer(choice: str = "external_fault", **fields: Any) -> dict[str, Any]:
    fields.setdefault("probabilities", {choice: 0.8})
    return {
        "model": "laya-test",
        "answers": {"failure_type": {"type": "choice", "choice": choice, **fields}},
        "usage": {"input_tokens": 120, "output_tokens": 4},
    }


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies: list[tuple[int, Any, dict[str, str]]] = []

    def reply(self, body: Any = None, status: int = 200, **headers: str) -> None:
        self.replies.append((status, answer() if body is None else body, headers))


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    for name in ("TYPESAFE_API_KEY", "TRIAGE_SYSTEMONE_BASE_URL", "TRIAGE_SYSTEMONE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    fake = FakeServer()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            fake.requests.append(
                {"path": self.path, "headers": dict(self.headers), "body": json.loads(raw)}
            )
            status, body, headers = fake.replies.pop(0) if fake.replies else (200, answer(), {})
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield fake
    httpd.shutdown()
    httpd.server_close()


def client(server: FakeServer, **kwargs: Any) -> SystemOneClassifier:
    kwargs.setdefault("retry_backoff_base", 0.0)
    return SystemOneClassifier(base_url=server.url, **kwargs)


# ── request shape ─────────────────────────────────────────────────────────────


def test_request_asks_one_choice_question_over_every_failure_type(server):
    client(server).classify(traj(), "book a flight")
    sent = server.requests[0]
    assert sent["path"] == "/v1/systemone"
    (question,) = sent["body"]["questions"].values()
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {ft.value for ft in FailureType}


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
def test_base_url_forms_hit_the_same_path(server, suffix):
    SystemOneClassifier(base_url=server.url + suffix).classify(traj(), "task")
    assert server.requests[0]["path"] == "/v1/systemone"


def test_model_and_auth_omitted_for_custom_server(server):
    client(server).classify(traj(), "task")
    assert "model" not in server.requests[0]["body"]
    assert "Authorization" not in server.requests[0]["headers"]


def test_explicit_model_and_key_are_sent(server):
    client(server, model="english", api_key="local-key").classify(traj(), "task")
    assert server.requests[0]["body"]["model"] == "english"
    assert server.requests[0]["headers"]["Authorization"] == "Bearer local-key"


def test_hosted_key_is_not_sent_to_a_custom_server(server, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "hosted-secret")
    client(server).classify(traj(), "task")
    assert "Authorization" not in server.requests[0]["headers"]


def test_key_whitespace_is_stripped(server):
    client(server, api_key="local-key\n").classify(traj(), "task")
    assert server.requests[0]["headers"]["Authorization"] == "Bearer local-key"


def test_base_url_from_env(server, monkeypatch):
    monkeypatch.setenv("TRIAGE_SYSTEMONE_BASE_URL", server.url)
    assert SystemOneClassifier().classify(traj(), "task") is FailureType.EXTERNAL_FAULT


def test_state_puts_newest_step_first_and_clips_long_fields(server):
    steps = [make_step(0, error="old error"), make_step(1, error="new " + "x" * 5000)]
    client(server).classify(traj(*steps), "t" * 5000)
    state = server.requests[0]["body"]["state"]
    assert state.index("new xxx") < state.index("old error")
    assert len(state) < 1200


def test_max_trajectory_steps_limits_what_is_sent(server):
    steps = [make_step(i, error=f"error-{i}") for i in range(4)]
    client(server, max_trajectory_steps=2).classify(traj(*steps), "task")
    state = server.requests[0]["body"]["state"]
    assert "error-3" in state and "error-2" in state
    assert "error-1" not in state


def test_tool_input_is_not_sent(server):
    client(server).classify(
        traj(make_step(tool_called="search", tool_input={"token": "s3cret"})), "task"
    )
    assert "s3cret" not in server.requests[0]["body"]["state"]


# ── construction ──────────────────────────────────────────────────────────────


def test_no_server_and_no_key_raises(server):
    with pytest.raises(ValueError, match="localhost:8000"):
        SystemOneClassifier()


@pytest.mark.parametrize("url", ["localhost:8000", "file:///etc/passwd"])
def test_non_http_base_url_raises(server, url):
    with pytest.raises(ValueError, match="http"):
        SystemOneClassifier(base_url=url)


def test_hosted_defaults(server, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "hosted-secret")
    clf = SystemOneClassifier()
    assert clf._url == "https://api.typesafe.ai/v1/systemone"
    assert clf._model == "jev-latest"
    assert clf._api_key == "hosted-secret"


def test_satisfies_classifier_protocol(server):
    assert isinstance(client(server), Classifier)


# ── response parsing ──────────────────────────────────────────────────────────


def test_confidence_is_probability_of_the_choice_not_the_confidence_field(server):
    server.reply(answer("timeout", confidence=0.99, probabilities={"timeout": 0.4}))
    result = client(server).classify_with_confidence(traj(), "task")
    assert (result.failure_type, result.confidence) == (FailureType.TIMEOUT, 0.4)


def test_answer_confidence_wins_over_probabilities(server):
    server.reply(answer("timeout", answer_confidence=0.6, probabilities={"timeout": 0.9}))
    assert client(server).classify_with_confidence(traj(), "task").confidence == 0.6


@pytest.mark.parametrize("probabilities", [None, [], {}, {"external_fault": "high"}])
def test_unusable_probability_gives_zero_confidence(server, probabilities):
    server.reply(answer(probabilities=probabilities))
    result = client(server).classify_with_confidence(traj(), "task")
    assert (result.failure_type, result.confidence) == (FailureType.EXTERNAL_FAULT, 0.0)


@pytest.mark.parametrize(
    "body",
    [answer("made_up"), {}, {"answers": {}}, {"answers": None}, [1], b"<html>not json"],
)
def test_bad_response_is_unknown(server, body):
    server.reply(body)
    result = client(server).classify_with_confidence(traj(), "task")
    assert (result.failure_type, result.confidence) == (FailureType.UNKNOWN, 0.0)


# ── errors and retries ────────────────────────────────────────────────────────


def test_transient_status_is_retried(server):
    server.reply({}, status=503)
    server.reply()
    assert client(server).classify(traj(), "task") is FailureType.EXTERNAL_FAULT
    assert len(server.requests) == 2


async def test_transient_status_is_retried_async(server):
    server.reply({}, status=429)
    server.reply()
    assert await client(server).aclassify(traj(), "task") is FailureType.EXTERNAL_FAULT
    assert len(server.requests) == 2


def test_auth_error_is_not_retried_and_is_logged(server, caplog):
    server.reply({"detail": "bad key"}, status=401)
    assert client(server).classify(traj(), "task") is FailureType.UNKNOWN
    assert len(server.requests) == 1
    assert "401" in caplog.text


def test_redirect_is_not_followed(server):
    server.reply({}, status=302, Location=f"{server.url}/elsewhere")
    assert client(server, api_key="k").classify(traj(), "task") is FailureType.UNKNOWN
    assert len(server.requests) == 1


def test_unreachable_server_is_unknown(server):
    clf = SystemOneClassifier(base_url="http://127.0.0.1:1", retry_backoff_base=0.0)
    assert clf.classify(traj(), "task") is FailureType.UNKNOWN


# ── integration ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "threshold,expected", [(0.9, FailureType.UNKNOWN), (0.8, FailureType.PLAN_INCOMPLETE)]
)
async def test_hybrid_confidence_gate(server, threshold, expected):
    server.reply(answer("plan_incomplete"))
    server.reply(answer("plan_incomplete"))
    hybrid = HybridClassifier(llm=client(server), confidence_threshold=threshold)
    unmatched = traj(make_step(error="nothing the rules recognize"))
    assert hybrid.classify(unmatched, "task") is expected
    assert await hybrid.aclassify(unmatched, "task") is expected


async def test_agent_classifies_and_records_usage(server):
    seen: list[triage.FailureContext] = []

    async def failing(task: str, **kwargs: Any) -> str:
        if not seen:
            raise RuntimeError("nothing the rules recognize")
        return "ok"

    async def retry(ctx: triage.FailureContext) -> triage.RecoveryAction:
        seen.append(ctx)
        return triage.RecoveryAction.RETRY()

    server.reply(answer("plan_incomplete"))
    agent = triage.Agent(
        failing,
        policy=triage.FailurePolicy(PLAN_INCOMPLETE=retry),
        classifier=client(server),
        max_tokens=100,
    )
    # 124 reported tokens exceed max_tokens=100, so the budget stops recovery.
    with pytest.raises(triage.TriageEscalationError):
        await agent.run("task")
    assert not seen
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "requested, answered, cap, escalates",
    [
        (None, "jev-1.14.0", 0.04, True),
        (None, "jev-1.14.0", 0.05, False),
        # laya-serve accepts Jev ids but answers as itself: a free local run.
        ("jev-latest", "laya-rl-agent", 0.04, False),
        # A response that names no model is priced by the requested one.
        ("jev-latest", None, 0.04, True),
    ],
)
async def test_max_cost_usd_counts_jev_classification(server, requested, answered, cap, escalates):
    calls = 0

    async def failing_once(task: str, **kwargs: Any) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("nothing the rules recognize")
        return "ok"

    async def retry(ctx: triage.FailureContext) -> triage.RecoveryAction:
        return triage.RecoveryAction.RETRY()

    body = answer("plan_incomplete")
    body["usage"] = {"input_tokens": 1_000_000, "output_tokens": 4}  # $0.042 on Jev
    if answered is None:
        del body["model"]
    else:
        body["model"] = answered
    server.reply(body)
    agent = triage.Agent(
        failing_once,
        policy=triage.FailurePolicy(PLAN_INCOMPLETE=retry),
        classifier=client(server, model=requested),
        max_cost_usd=cap,
    )
    if escalates:
        with pytest.raises(triage.TriageEscalationError, match="max_cost_usd"):
            await agent.run("task")
        assert calls == 1
    else:
        assert await agent.run("task") == "ok"
        assert calls == 2


def test_exported_lazily_from_both_packages():
    assert triage.SystemOneClassifier is SystemOneClassifier
    assert triage.classifier.SystemOneClassifier is SystemOneClassifier
