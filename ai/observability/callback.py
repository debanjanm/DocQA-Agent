"""LangChain callback that records every chat-model call into a :class:`Trace`.

Pass it in the run config (``config={"callbacks": [TraceCallback(trace)]}``): LangChain then
hands it to every model call inside the agent graph, on whichever thread runs it.
"""

import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from ai.observability.pricing import cost_usd
from ai.observability.trace import LLMCall, Trace

# ── Usage extraction ─────────────────────────────────────────────────────────


def _usage_from_result(response: LLMResult) -> tuple[int, int, float | None]:
    """(input tokens, output tokens, provider-reported cost) from a model result."""
    in_tok = out_tok = 0
    for generations in response.generations:
        for gen in generations:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None)
            if usage:
                in_tok += int(usage.get("input_tokens", 0))
                out_tok += int(usage.get("output_tokens", 0))
    token_usage = (response.llm_output or {}).get("token_usage") or {}
    if not (in_tok or out_tok):
        in_tok = int(token_usage.get("prompt_tokens", 0))
        out_tok = int(token_usage.get("completion_tokens", 0))
    reported = token_usage.get("cost")
    return in_tok, out_tok, float(reported) if isinstance(reported, int | float) else None


def _model_name(kwargs: dict[str, Any], metadata: dict[str, Any] | None) -> str:
    params = kwargs.get("invocation_params") or {}
    return str(params.get("model") or params.get("model_name") or (metadata or {}).get("ls_model_name") or "unknown")


# ── Callback ─────────────────────────────────────────────────────────────────


class TraceCallback(BaseCallbackHandler):
    """Adds one :class:`LLMCall` per finished model call to the trace."""

    def __init__(self, trace: Trace) -> None:
        self.trace = trace
        self._starts: dict[UUID, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Remember when and with which model the call started."""
        with self._lock:
            self._starts[run_id] = (time.monotonic(), _model_name(kwargs, metadata))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Record tokens, latency and cost of the finished call."""
        with self._lock:
            t0, model = self._starts.pop(run_id, (time.monotonic(), "unknown"))
        in_tok, out_tok, reported = _usage_from_result(response)
        cost = reported if reported is not None else cost_usd(model, in_tok, out_tok)
        self.trace.add_llm_call(
            LLMCall(
                model=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                duration_ms=round((time.monotonic() - t0) * 1000, 1),
                cost_usd=cost,
            )
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Drop the start record of a failed call; the trace notes the error at the end."""
        with self._lock:
            self._starts.pop(run_id, None)
