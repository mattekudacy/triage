"""
triage.classifier.systemone
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Semantic failure classifier backed by a "System One" decision model, over the
``POST /v1/systemone`` protocol: send state plus a typed question, get back one
of the listed options with probabilities, instead of free text to parse.

Two servers speak this protocol. Laya is open (Apache-2.0) and runs locally with
no account or key; TypeSafe's hosted Jev needs a key::

    # Laya, local:  pip install "laya[serve]" && laya-serve
    clf = SystemOneClassifier(base_url="http://localhost:8000")

    # Jev, hosted (reads TYPESAFE_API_KEY)
    clf = SystemOneClassifier()

    # Decline low-probability answers
    clf = HybridClassifier(llm=SystemOneClassifier(base_url=...), confidence_threshold=...)

No extra to install: requests go through the standard library.

On hosted Jev the probability did not separate right answers from guesses on triage's
training corpora (docs/known-limitations.md), and no threshold is recommended. Local Laya
is unmeasured. Calibrate any threshold on your own labeled data before relying on it.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import anyio

from triage.classifier.base import ClassificationResult
from triage.pricing import lookup_cost
from triage.taxonomy import FailureType, Step
from triage.trajectory import Trajectory
from triage.usage import Usage

_logger = logging.getLogger("triage")

_HOSTED_BASE_URL = "https://api.typesafe.ai"
_HOSTED_MODEL = "jev-latest"
_QUESTION_ID = "failure_type"
_INSTRUCTIONS = "Why did this agent run fail?"

# Keep each description short. Laya fits the instructions and all nine options
# into 192 tokens by default, and cuts every option down once they overflow.
_CRITERIA: dict[FailureType, str] = {
    FailureType.WRONG_TOOL_CALLED: "called a tool that does not exist",
    FailureType.CONSTRAINT_IGNORED: "broke a rule it was given",
    FailureType.LOOP_DETECTED: "repeated the same step",
    FailureType.PLAN_INCOMPLETE: "stopped before finishing the task",
    FailureType.SCHEMA_MISMATCH: "malformed arguments or output format",
    FailureType.CONTEXT_OVERFLOW: "input too long for the model",
    FailureType.EXTERNAL_FAULT: "outside service returned an error",
    FailureType.TIMEOUT: "operation took too long",
    FailureType.UNKNOWN: "unclear, or none of the others",
}

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 529}
_MAX_RESPONSE_BYTES = 1_000_000
_MAX_ERROR_CHARS = 500
_MAX_FIELD_CHARS = 200
_MAX_TASK_CHARS = 300


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib re-sends the Authorization header to a redirect target, even on
    another host, so redirects are refused and surface as an HTTP error."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_STATUS_CODES
    # URLError (refused, DNS, connect timeout) and a read timeout are both OSError.
    return isinstance(exc, (OSError, http.client.HTTPException))


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def _render_step(step: Step) -> list[str]:
    # The error goes first: it is the strongest evidence, and the end of a long
    # state is what gets cut.
    lines = [f"[{step.index}]"]
    if step.error:
        lines.append(f"  error: {_clip(step.error, _MAX_ERROR_CHARS)}")
    if step.exception_type:
        lines.append(f"  exception: {_clip(step.exception_type, _MAX_FIELD_CHARS)}")
    lines.append(f"  action: {_clip(step.action, _MAX_FIELD_CHARS)}")
    if step.agent_id:
        lines.append(f"  agent: {_clip(step.agent_id, _MAX_FIELD_CHARS)}")
    if step.tool_called:
        lines.append(f"  tool: {_clip(step.tool_called, _MAX_FIELD_CHARS)}")
    if step.llm_output:
        lines.append(f"  llm_output: {_clip(step.llm_output, _MAX_FIELD_CHARS)}")
    return lines


def _probability(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        return None
    return max(0.0, min(1.0, float(value)))


def _parse_answer(body: Any) -> ClassificationResult:
    """Read the answer out of a response body. Raises if the body has no choice
    answer at all; a choice outside the taxonomy is UNKNOWN with confidence 0.

    The confidence is the probability of the chosen option, not the response's
    ``confidence`` field: Jev and Laya define that field differently (a rescaled
    top probability and an entropy score), so one threshold could not apply to
    both. Laya's ``answer_confidence`` is its calibrated form of that probability.
    """
    answer = body["answers"][_QUESTION_ID]
    choice = answer["choice"]
    try:
        failure_type = FailureType(choice)
    except ValueError:
        return ClassificationResult(FailureType.UNKNOWN, 0.0)
    confidence = _probability(answer.get("answer_confidence"))
    if confidence is None:
        probabilities = answer.get("probabilities")
        if isinstance(probabilities, dict):
            confidence = _probability(probabilities.get(choice))
    return ClassificationResult(failure_type, confidence if confidence is not None else 0.0)


class SystemOneClassifier:
    """Semantic failure classifier backed by a System One decision model.

    Satisfies the ``Classifier`` protocol and also defines ``aclassify()``,
    ``classify_with_confidence()`` and ``aclassify_with_confidence()``, so it
    works anywhere ``LLMClassifier`` does, including as the fallback in
    ``HybridClassifier``.

    Any request or response error resolves to ``UNKNOWN`` (confidence 0.0) and
    is logged as ``systemone_failed``.

    Parameters
    ----------
    api_key:
        Sent as a bearer token. ``TYPESAFE_API_KEY`` is read only when talking
        to hosted Jev, so that key is never sent to another server; pass
        ``api_key=`` for a ``base_url`` server that requires one.
    base_url:
        Server root (or ``.../v1``), e.g. ``http://localhost:8000`` for
        ``laya-serve``. ``None`` means hosted Jev, unless
        ``TRIAGE_SYSTEMONE_BASE_URL`` is set.
    model:
        Defaults to ``TRIAGE_SYSTEMONE_MODEL``, else ``jev-latest`` for hosted
        Jev. With ``base_url`` it is omitted, which lets ``laya-serve`` route.
    max_trajectory_steps:
        How many recent steps to send, newest first. Models with a small context
        window may only read the newest few.
    timeout:
        Seconds per request.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_trajectory_steps: int = 10,
        max_retries: int = 1,
        retry_backoff_base: float = 0.5,
        timeout: float = 10.0,
    ) -> None:
        base = base_url or os.environ.get("TRIAGE_SYSTEMONE_BASE_URL") or None
        hosted = base is None or base.rstrip("/").removesuffix("/v1") == _HOSTED_BASE_URL
        key = api_key or (os.environ.get("TYPESAFE_API_KEY") if hosted else None)
        # Stripped: a trailing newline makes http.client reject the header, and
        # its error message quotes the key.
        self._api_key = (key or "").strip() or None
        if base is None and self._api_key is None:
            raise ValueError(
                "SystemOneClassifier needs a server.\n"
                "  Laya (local, no key): SystemOneClassifier(base_url='http://localhost:8000')\n"
                "  Jev (hosted):         set TYPESAFE_API_KEY or pass api_key="
            )
        base = (base or _HOSTED_BASE_URL).rstrip("/")
        if urllib.parse.urlsplit(base).scheme not in ("http", "https"):
            raise ValueError(f"base_url must be an http(s) URL, got {base!r}")
        suffix = "/systemone" if base.endswith("/v1") else "/v1/systemone"
        self._url = base + suffix
        self._model = (
            model or os.environ.get("TRIAGE_SYSTEMONE_MODEL") or (_HOSTED_MODEL if hosted else None)
        )
        self._max_trajectory_steps = max_trajectory_steps
        self._max_retries = max_retries
        self._retry_backoff_base = retry_backoff_base
        self._timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _build_state(self, trajectory: Trajectory, task: str) -> str:
        """Serialize newest step first: a server with a small window drops the
        end of the text, which must not be the step that failed."""
        lines = ["Agent run, newest step first."]
        for step in reversed(trajectory.last_n_steps(self._max_trajectory_steps)):
            lines.extend(_render_step(step))
        lines.append(f"Task: {_clip(task, _MAX_TASK_CHARS)}")
        return "\n".join(lines)

    def _build_payload(self, trajectory: Trajectory, task: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state": self._build_state(trajectory, task),
            "questions": {
                _QUESTION_ID: {
                    "type": "choice",
                    "instructions": _INSTRUCTIONS,
                    "criteria": {ft.value: text for ft, text in _CRITERIA.items()},
                }
            },
        }
        if self._model:
            payload["model"] = self._model
        return payload

    def _post(self, payload: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            self._url, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        with self._opener.open(request, timeout=self._timeout) as response:
            return json.loads(response.read(_MAX_RESPONSE_BYTES))

    def _report_usage(self, body: Any) -> None:
        try:
            from triage.agent import _record_usage_var  # lazy to avoid circular import

            record_fn = _record_usage_var.get()
            usage = body.get("usage")
            if record_fn is None or not usage:
                return
            in_t = int(usage.get("input_tokens") or 0)
            out_t = int(usage.get("output_tokens") or 0)
            # Price the model that answered, not the one requested: laya-serve
            # accepts Jev ids but answers as itself, and must not be billed as Jev.
            model = str(body.get("model") or self._model or "")
            cost = lookup_cost(model, in_t, out_t)
            record_fn(Usage(input_tokens=in_t, output_tokens=out_t, cost_usd=cost))
        except Exception:
            pass  # usage reporting is best-effort; never break classification

    def _log_failure(self, exc: Exception) -> None:
        # Type and status only: an error body can echo the request.
        status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
        _logger.warning(
            "[triage] System One classification failed (%s%s) — returning unknown",
            type(exc).__name__,
            f" {status}" if status else "",
            extra={"triage_event": "systemone_failed"},
        )

    def classify_with_confidence(self, trajectory: Trajectory, task: str) -> ClassificationResult:
        """The chosen ``FailureType`` and the model's probability for it."""
        try:
            payload = self._build_payload(trajectory, task)
            for attempt in range(self._max_retries + 1):
                try:
                    body = self._post(payload)
                    break
                except Exception as exc:
                    if attempt >= self._max_retries or not _is_retryable(exc):
                        raise
                    time.sleep(self._retry_backoff_base * (2**attempt))
            self._report_usage(body)
            return _parse_answer(body)
        except Exception as exc:
            self._log_failure(exc)
            return ClassificationResult(FailureType.UNKNOWN, 0.0)

    async def aclassify_with_confidence(
        self, trajectory: Trajectory, task: str
    ) -> ClassificationResult:
        """Async counterpart to ``classify_with_confidence()``. Each request
        runs in a worker thread; retry backoff does not block the event loop."""
        try:
            payload = self._build_payload(trajectory, task)
            for attempt in range(self._max_retries + 1):
                try:
                    body = await anyio.to_thread.run_sync(self._post, payload)
                    break
                except Exception as exc:
                    if attempt >= self._max_retries or not _is_retryable(exc):
                        raise
                    await anyio.sleep(self._retry_backoff_base * (2**attempt))
            self._report_usage(body)
            return _parse_answer(body)
        except Exception as exc:
            self._log_failure(exc)
            return ClassificationResult(FailureType.UNKNOWN, 0.0)

    def classify(self, trajectory: Trajectory, task: str) -> FailureType:
        return self.classify_with_confidence(trajectory, task).failure_type

    async def aclassify(self, trajectory: Trajectory, task: str) -> FailureType:
        return (await self.aclassify_with_confidence(trajectory, task)).failure_type
