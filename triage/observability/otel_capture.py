"""
triage.observability.otel_capture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Opt-in auto-capture of the OpenTelemetry spans a wrapped callable emits, so
``Agent.run()`` can build its trajectory without hand-written ``record_step()``
calls or a user-managed exporter. Design: ``docs/plans/2026-12-18-otel-span-autocapture-design.md``.

Opt in by installing one :class:`SpanCollector` on your tracer provider::

    provider.add_span_processor(SpanCollector())

``Agent`` never touches global OTel state. For each attempt of a ``run()`` it
publishes a private sink in a ``ContextVar``; the collector appends every span
that ends inside that attempt's context to the sink. At the end of the attempt,
if the callable recorded no steps itself, the sink is converted with
``trajectory_from_spans(..., renumber=True)`` and fed through ``record_step``.

Scope in v1 (deliberate): ``run()``/``resume()`` only, not ``stream()``; manual
``record_step()`` wins per attempt (no mixing, no fuzzy de-duplication); spans
that end after the attempt are missed. Captured steps are risk-scored at
harvest, which is *after* the tool ran, so the scorer cannot block them.

This module imports nothing from OpenTelemetry: ``SpanCollector`` implements
the ``SpanProcessor`` interface by duck typing, so it is importable without the
``otel`` extra and costs nothing when no collector is installed.
"""

from __future__ import annotations

import contextvars
import logging
from typing import Any

logger = logging.getLogger("triage")

DEFAULT_MAX_SPANS = 10_000


class _CaptureSink:
    """Spans ended during one attempt of one run."""

    def __init__(self) -> None:
        self.spans: list[Any] = []
        self.overflowed = False


_capture_sink_var: contextvars.ContextVar[_CaptureSink | None] = contextvars.ContextVar(
    "triage_capture_sink", default=None
)


class SpanCollector:
    """A ``SpanProcessor`` that forwards ended spans to the current triage run.

    Spans ended outside a triage attempt are ignored, as are triage's own
    ``triage.*`` spans. ``max_spans`` bounds memory per attempt: beyond it
    further spans are dropped and a warning is logged once.
    """

    def __init__(self, max_spans: int = DEFAULT_MAX_SPANS) -> None:
        self._max_spans = max_spans

    # SpanProcessor interface -------------------------------------------------
    def on_start(self, span: Any, parent_context: Any = None) -> None:  # noqa: ARG002
        return None

    def on_end(self, span: Any) -> None:
        try:
            sink = _capture_sink_var.get()
            if sink is None:
                return
            if str(getattr(span, "name", "")).startswith("triage."):
                return
            if len(sink.spans) >= self._max_spans:
                if not sink.overflowed:
                    sink.overflowed = True
                    logger.warning(
                        "[triage] span capture cap reached (%d); further spans dropped",
                        self._max_spans,
                        extra={"triage_event": "span_capture_overflow"},
                    )
                return
            sink.spans.append(span)
        except Exception:  # a processor must never break the run
            logger.debug("[triage] SpanCollector.on_end failed", exc_info=True)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:  # noqa: ARG002
        return True
