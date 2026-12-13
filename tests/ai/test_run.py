from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk, ToolMessage

import ai.agent.run as run_mod


class FakeAgent:
    def __init__(self, citations):
        self.citations = citations

    def stream(self, _inputs, stream_mode):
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
