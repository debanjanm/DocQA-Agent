"""Per-request trace: timed spans (searches) and LLM calls (model, tokens, cost).

One :class:`Trace` covers one chat turn or one eval question. The agent's search tool adds a
span per search; :class:`~ai.observability.callback.TraceCallback` adds one entry per model
call. Both can run on worker threads, so every write takes the trace's lock.
"""

import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

# ── Records ──────────────────────────────────────────────────────────────────


@dataclass
class Span:
    """A timed step inside a trace, e.g. one knowledge-base search."""

    name: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMCall:
    """One model call with its token usage and, when known, its cost in USD."""

    model: str
    input_tokens: int
    output_tokens: int
    duration_ms: float
    cost_usd: float | None = None


# ── Trace ────────────────────────────────────────────────────────────────────


class Trace:
    """Collects spans and LLM calls for one request; thread-safe."""

    def __init__(self, name: str, **attrs: Any) -> None:
        self.trace_id = uuid.uuid4().hex
        self.name = name
        self.attrs: dict[str, Any] = dict(attrs)
        self.started_at = datetime.now(UTC).isoformat()
        self.spans: list[Span] = []
        self.llm_calls: list[LLMCall] = []
        self.duration_ms: float | None = None
        self.error: str | None = None
        self._t0 = time.monotonic()
        self._lock = threading.Lock()

    def elapsed_ms(self) -> float:
        """Milliseconds since the trace started."""
        return (time.monotonic() - self._t0) * 1000

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        """Time a block as a span; set more attributes on the yielded span inside the block."""
        record = Span(name=name, start_ms=round(self.elapsed_ms(), 1), attrs=dict(attrs))
        t0 = time.monotonic()
        try:
            yield record
        finally:
            record.duration_ms = round((time.monotonic() - t0) * 1000, 1)
            with self._lock:
                self.spans.append(record)

    def add_llm_call(self, call: LLMCall) -> None:
        """Record one model call."""
        with self._lock:
            self.llm_calls.append(call)

    def finish(self, error: str | None = None) -> "Trace":
        """Stop the clock (first call wins) and note an error, if any."""
        if self.duration_ms is None:
            self.duration_ms = round(self.elapsed_ms(), 1)
        if error:
            self.error = error
        return self

    # ── Views ────────────────────────────────────────────────────────────────

    def totals(self) -> dict[str, Any]:
        """Token, cost and search totals. Cost is None when any call's price is unknown."""
        with self._lock:
            calls, spans = list(self.llm_calls), list(self.spans)
        costs = [c.cost_usd for c in calls]
        known = all(c is not None for c in costs)
        return {
            "llm_calls": len(calls),
            "input_tokens": sum(c.input_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "cost_usd": round(sum(c for c in costs if c is not None), 6) if known else None,
            "searches": sum(1 for s in spans if s.name == "search"),
            "search_ms": round(sum(s.duration_ms for s in spans if s.name == "search"), 1),
            "llm_ms": round(sum(c.duration_ms for c in calls), 1),
        }

    def summary(self) -> dict[str, Any]:
        """Compact view for the UI and logs: id, latency, models and totals."""
        with self._lock:
            models = sorted({c.model for c in self.llm_calls})
        return {
            "trace_id": self.trace_id,
            "duration_ms": self.duration_ms,
            "models": models,
            "error": self.error,
            **self.totals(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-serialisable record, as written to the trace log."""
        with self._lock:
            spans = [asdict(s) for s in self.spans]
            calls = [asdict(c) for c in self.llm_calls]
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "attrs": self.attrs,
            "totals": self.totals(),
            "spans": spans,
            "llm_calls": calls,
        }
