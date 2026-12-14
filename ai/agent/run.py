"""Run the DocQA agent without the web stack: stream an answer, or get it whole.

Used by the FastAPI `/chat` endpoint, the evals, the notebooks and `examples/`. The answer
ends with the verified Sources footer from `CitationLog`. Pass a `Trace` to record the turn's
searches and model calls (latency, tokens, cost).
"""

from collections.abc import Iterator

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig

from ai.agent.agent import make_kb_agent
from ai.agent.citations import CitationLog
from ai.observability import Trace, TraceCallback


def _chunk_text(chunk: AIMessageChunk) -> str:
    content = chunk.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return content


def run_config(trace: Trace | None) -> RunnableConfig:
    """LangGraph run config that sends every model call to the trace, if there is one."""
    return RunnableConfig(callbacks=[TraceCallback(trace)]) if trace is not None else RunnableConfig()


def stream_answer(
    kb_slug: str,
    messages: list[dict],
    *,
    mode: str = "instant",
    memory_context: str = "",
    citations: CitationLog | None = None,
    trace: Trace | None = None,
) -> Iterator[str]:
    """Yield answer text deltas for the last user message, then the Sources footer."""
    citations = citations if citations is not None else CitationLog()
    agent = make_kb_agent(kb_slug, memory_context=memory_context, mode=mode, citations=citations, trace=trace)
    parts: list[str] = []
    for chunk, _metadata in agent.stream({"messages": messages}, config=run_config(trace), stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk) and (text := _chunk_text(chunk)):
            parts.append(text)
            yield text
    footer = citations.footer("".join(parts))
    if footer:
        yield footer


def answer(
    kb_slug: str,
    question: str,
    *,
    mode: str = "instant",
    citations: CitationLog | None = None,
    trace: Trace | None = None,
) -> str:
    """One-shot question -> full answer with Sources footer. No memory, no history."""
    messages = [{"role": "user", "content": question}]
    return "".join(stream_answer(kb_slug, messages, mode=mode, citations=citations, trace=trace))
