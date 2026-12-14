import json

from ai.observability import LLMCall, Trace, read_traces, record_trace, summarize_traces
from ai.observability.store import percentile


def _trace(cost=0.001, mode="instant"):
    t = Trace("chat", mode=mode)
    with t.span("search", query="pto") as s:
        s.attrs["sources"] = ["pto.md"]
    t.add_llm_call(LLMCall("m", 100, 20, 50.0, cost))
    t.add_llm_call(LLMCall("m", 200, 30, 70.0, cost))
    return t.finish()


def test_totals_sum_tokens_cost_and_searches():
    totals = _trace().totals()
    assert totals["input_tokens"] == 300 and totals["output_tokens"] == 50
    assert totals["cost_usd"] == 0.002 and totals["searches"] == 1 and totals["llm_calls"] == 2


def test_cost_is_unknown_when_any_call_has_no_price():
    t = _trace()
    t.add_llm_call(LLMCall("other", 1, 1, 1.0, None))
    assert t.totals()["cost_usd"] is None


def test_finish_keeps_first_duration_and_records_error():
    t = Trace("chat")
    first = t.finish().duration_ms
    t.finish(error="Boom")
    assert t.duration_ms == first and t.summary()["error"] == "Boom"


def test_to_dict_is_json_serialisable():
    d = json.loads(json.dumps(_trace().to_dict()))
    assert d["spans"][0]["attrs"]["sources"] == ["pto.md"] and len(d["llm_calls"]) == 2


def test_record_read_and_summarize(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    record_trace(_trace(mode="instant"), path=path)
    record_trace(_trace(cost=None, mode="deep"), path=path)
    rows = read_traces(path=path)
    assert [r["attrs"]["mode"] for r in rows] == ["deep", "instant"]  # newest first
    assert len(read_traces(path=path, mode="deep")) == 1
    s = summarize_traces(rows)
    assert s["all"]["n"] == 2 and s["all"]["cost_unknown"] == 1
    assert s["by_mode"]["instant"]["avg_cost_usd"] == 0.002 and s["by_mode"]["deep"]["avg_cost_usd"] is None


def test_read_traces_missing_file_is_empty(tmp_path):
    assert read_traces(path=tmp_path / "nope.jsonl") == []


def test_percentile_nearest_rank():
    assert percentile([], 50) is None
    assert percentile([1, 2, 3, 4], 50) == 2 and percentile([1, 2, 3, 4], 95) == 4
