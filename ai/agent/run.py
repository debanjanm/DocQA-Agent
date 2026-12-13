"""Run the DocQA agent without the web stack: stream an answer, or get it whole.

Used by the FastAPI `/chat` endpoint, the notebooks and `examples/`. The answer ends
with the verified Sources footer from `CitationLog`.
"""

from collections.abc import Iterator

from langchain_core.messages import AIMessageChunk

from ai.agent.agent import make_kb_agent
from ai.agent.citations import CitationLog


def _chunk_text(chunk: AIMessageChunk) -> str:
    content = chunk.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return content


def stream_answer(
    kb_slug: str,
    messages: list[dict],
    *,
    mode: str = "instant",
    memory_context: str = "",
    citations: CitationLog | None = None,
) -> Iterator[str]:
    """Yield answer text deltas for the last user message, then the Sources footer."""
    citations = citations if citations is not None else CitationLog()
    agent = make_kb_agent(kb_slug, memory_context=memory_context, mode=mode, citations=citations)
    parts: list[str] = []
    for chunk, _metadata in agent.stream({"messages": messages}, stream_mode="messages"):
        if isinstance(chunk, AIMessageChunk) and (text := _chunk_text(chunk)):
            parts.append(text)
            yield text
    footer = citations.footer("".join(parts))
    if footer:
        yield footer


def answer(kb_slug: str, question: str, *, mode: str = "instant") -> str:
    """One-shot question -> full answer with Sources footer. No memory, no history."""
    return "".join(stream_answer(kb_slug, [{"role": "user", "content": question}], mode=mode))
