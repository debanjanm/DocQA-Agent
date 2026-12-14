import uuid

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

import ai.observability.callback as cb_mod
from ai.observability import Trace, TraceCallback


def _result(usage=None, llm_output=None):
    msg = AIMessage(content="hi", usage_metadata=usage) if usage else AIMessage(content="hi")
    return LLMResult(generations=[[ChatGeneration(message=msg)]], llm_output=llm_output)


def _run(callback, result, model="openai/x"):
    run_id = uuid.uuid4()
    callback.on_chat_model_start({}, [[]], run_id=run_id, invocation_params={"model": model})
    callback.on_llm_end(result, run_id=run_id)


def test_records_usage_and_priced_cost(monkeypatch):
    monkeypatch.setattr(cb_mod, "cost_usd", lambda m, i, o: 0.5 if m == "openai/x" else None)
    trace = Trace("t")
    _run(TraceCallback(trace), _result({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    call = trace.llm_calls[0]
    assert (call.model, call.input_tokens, call.output_tokens, call.cost_usd) == ("openai/x", 10, 5, 0.5)


def test_provider_reported_cost_wins_and_llm_output_fallback(monkeypatch):
    monkeypatch.setattr(cb_mod, "cost_usd", lambda *a: 99.0)
    trace = Trace("t")
    out = {"token_usage": {"prompt_tokens": 7, "completion_tokens": 3, "cost": 0.0012}}
    _run(TraceCallback(trace), _result(llm_output=out))
    call = trace.llm_calls[0]
    assert (call.input_tokens, call.output_tokens, call.cost_usd) == (7, 3, 0.0012)


def test_error_drops_pending_start():
    callback = TraceCallback(Trace("t"))
    run_id = uuid.uuid4()
    callback.on_chat_model_start({}, [[]], run_id=run_id, metadata={"ls_model_name": "m"})
    callback.on_llm_error(RuntimeError("x"), run_id=run_id)
    assert callback._starts == {}
