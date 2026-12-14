from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk, ToolMessage

import ai.agent.run as run_mod


class FakeAgent:
    def __init__(self, citations):
        self.citations = citations

    def stream(self, _inputs, stream_mode, config=None):
        assert stream_mode == "messages"
        self.citations.add(Document(page_content="PTO is 20 days.", metadata={"source": "pto.md"}))
        yield ToolMessage(content="ignored", tool_call_id="t1"), {}
        yield AIMessageChunk(content="You get 20 days "), {}
        yield AIMessageChunk(content=[{"type": "text", "text": "of PTO [1]."}, {"type": "tool_use"}]), {}


def test_answer_streams_text_then_sources_footer(monkeypatch):
    monkeypatch.setattr(run_mod, "make_kb_agent", lambda *a, citations, **kw: FakeAgent(citations))
    out = run_mod.answer("hr-policies", "How much PTO?")
    assert out.startswith("You get 20 days of PTO [1].")
    assert "pto.md" in out


def test_trace_passes_callback_and_search_spans(monkeypatch):
    from ai.observability import Trace, TraceCallback

    seen = {}

    class ConfigAgent(FakeAgent):
        def stream(self, _inputs, stream_mode, config=None):
            seen["config"] = config
            yield from super().stream(_inputs, stream_mode)

    def make(*a, citations, trace=None, **kw):
        seen["trace"] = trace
        return ConfigAgent(citations)

    monkeypatch.setattr(run_mod, "make_kb_agent", make)
    trace = Trace("chat")
    run_mod.answer("hr-policies", "How much PTO?", trace=trace)
    assert seen["trace"] is trace
    assert isinstance(seen["config"]["callbacks"][0], TraceCallback)
    assert run_mod.run_config(None) == {}
