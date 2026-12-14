"""Trace log: append one JSON line per trace, read recent ones back, summarise them.

A local JSONL file keeps the app dependency-free and is easy to load in pandas or a notebook.
Set ``TRACING_ENABLED=false`` to turn writing off; ``TRACE_PATH`` moves the file.
"""

import json
import logging
import math
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from ai.config import get_settings
from ai.observability.trace import Trace

logger = logging.getLogger(__name__)

_write_lock = threading.Lock()

# ── Write and read ───────────────────────────────────────────────────────────


def record_trace(trace: Trace, path: Path | None = None) -> None:
    """Finish the trace, log a one-line summary and append it to the trace log."""
    trace.finish()
    s = trace.summary()
    logger.info(
        "trace %s name=%s duration_ms=%s llm_calls=%d searches=%d tokens_in=%d tokens_out=%d cost_usd=%s",
        trace.trace_id,
        trace.name,
        s["duration_ms"],
        s["llm_calls"],
        s["searches"],
        s["input_tokens"],
        s["output_tokens"],
        s["cost_usd"],
    )
    settings = get_settings()
    if not settings.tracing_enabled:
        return
    target = path or settings.trace_path
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict()) + "\n")
    except OSError:
        logger.exception("could not write trace to %s", target)


def read_traces(limit: int = 100, path: Path | None = None, **attrs: Any) -> list[dict]:
    """Most recent traces first, optionally only those whose attrs match (e.g. ``mode="deep"``)."""
    target = path or get_settings().trace_path
    if not target.exists():
        return []
    rows = []
    for line in target.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if all(row.get("attrs", {}).get(k) == v for k, v in attrs.items()):
            rows.append(row)
    return rows[::-1][:limit]


# ── Summary ──────────────────────────────────────────────────────────────────


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100), or None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _stats(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    latencies = [r["duration_ms"] for r in rows if r.get("duration_ms") is not None]
    totals = [r.get("totals", {}) for r in rows]
    costs = [t.get("cost_usd") for t in totals]
    known_costs = [c for c in costs if c is not None]
    return {
        "n": n,
        "errors": sum(1 for r in rows if r.get("error")),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "avg_llm_calls": round(sum(t.get("llm_calls", 0) for t in totals) / n, 2) if n else None,
        "avg_searches": round(sum(t.get("searches", 0) for t in totals) / n, 2) if n else None,
        "avg_input_tokens": round(sum(t.get("input_tokens", 0) for t in totals) / n) if n else None,
        "avg_output_tokens": round(sum(t.get("output_tokens", 0) for t in totals) / n) if n else None,
        "avg_cost_usd": round(sum(known_costs) / len(known_costs), 6) if known_costs else None,
        "total_cost_usd": round(sum(known_costs), 6) if known_costs else None,
        "cost_unknown": len(costs) - len(known_costs),
    }


def summarize_traces(rows: list[dict], group_by: str = "mode") -> dict[str, Any]:
    """Latency percentiles, tokens and cost overall and per ``attrs[group_by]`` value."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("attrs", {}).get(group_by, "unknown"))].append(r)
    return {"all": _stats(rows), "by_" + group_by: {k: _stats(v) for k, v in sorted(groups.items())}}
