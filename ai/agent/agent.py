"""Deep agent bound to a single KB's retrieval tool."""

import logging
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph

from ai.agent.citations import CitationLog, source_label
from ai.config import get_settings
from ai.observability.trace import Trace
from ai.retrieval import search
from etl.kb import list_kb_documents

logger = logging.getLogger(__name__)

# ── Settings and prompts ─────────────────────────────────────────────────────

SKILLS_DIR = Path(__file__).resolve().parent / "skills"

_BASE_SYSTEM_PROMPT = """You are the DocQA Agent chat assistant. Answer the user's question using ONLY the
`search_knowledge_base` tool's results as your source of truth for the currently selected knowledge base.

Before searching, look at the conversation history. If the latest question is a follow-up that relies on
earlier context — pronouns ("it", "that", "them"), implied subjects ("what about remote workers?", "and for
Q2?"), or comparisons to something asked before — rewrite it into a self-contained query that names the
actual subject explicitly, then search with THAT rewritten query. Do not search with a pronoun or an
elliptical fragment that only makes sense next to the prior turn.

Always call `search_knowledge_base` with the (possibly rewritten) question first — do not ask a clarifying question before
searching, and do not assume the knowledge base is ambiguous just because the question alone could be. After
reviewing the results, ask ONE concise follow-up question only if the results themselves are genuinely
ambiguous — e.g. they span multiple distinct companies, documents, or time periods that could each answer
differently, and the user didn't say which. If the results clearly point to one answer, answer directly.

If the knowledge base doesn't contain the answer, say so plainly instead of guessing. Every passage you get
back is numbered `[n]`. Support every fact you state with the number(s) of the passage(s) it came from, written
right after the claim, e.g. "18 days [2]". Only use numbers that appear in THIS turn's tool results — never
invent a number or reuse one from an earlier turn. Do not state facts that have no supporting passage. Be
concise and direct. Only use file tools to read a skill's full instructions when its description matches the
task — never for anything else."""

# Per-mode prompt suffix and passages per search; model choice is in make_kb_agent.
# A future deep-research mode extends these two tables.
_MODE_PROMPTS = {
    "instant": "Search once (twice at most), then answer concisely.",
    "deep": (
        "Think before answering: break the question into sub-questions, run one search per sub-question "
        "(at least two searches for comparisons or aggregations), reconcile the results, and check that every "
        "claim carries a [n] citation. State any conflict between passages or any gap in the knowledge base."
    ),
}
_MODE_K = {"instant": 6, "deep": 10}


# ── Model and agent ──────────────────────────────────────────────────────────


def _traced_search(trace: Trace | None, kb_slug: str, query: str, k: int) -> list:
    """Run `search`, recording it as a span on the trace when there is one."""
    if trace is None:
        return search(kb_slug, query, k=k)
    with trace.span("search", kb=kb_slug, query=query, k=k) as span:
        docs = search(kb_slug, query, k=k)
        span.attrs["sources"] = [source_label(d) for d in docs]
    return docs


def get_model(model_name: str) -> ChatOpenAI:
    """Create the OpenRouter chat model used by the agent."""
    logger.info("creating chat model via openrouter model=%s", model_name)
    settings = get_settings()
    return ChatOpenAI(
        model=model_name,
        api_key=settings.require_api_key(),
        base_url=settings.openrouter_base_url,
        streaming=True,
        stream_usage=True,  # token counts on streamed replies, for tracing
    )


def make_kb_agent(
    kb_slug: str,
    memory_context: str = "",
    mode: str = "instant",
    citations: CitationLog | None = None,
    trace: Trace | None = None,
) -> CompiledStateGraph:
    """Build the DocQA deep agent for one knowledge base.

    Args:
        kb_slug: KB to search.
        memory_context: Recalled-memory block appended to the system prompt.
        mode: "instant" (small model, one search) or "deep" (larger model, per-sub-question searches).
        citations: Log that numbers retrieved passages; a fresh one is made if omitted.
        trace: When given, every search is recorded on it as a timed span.

    Returns:
        A compiled deepagents graph with the KB search and document-list tools.
    """
    logger.info("building deep agent kb_slug=%s mode=%s", kb_slug, mode)
    citations = citations if citations is not None else CitationLog()
    settings = get_settings()
    model_name = settings.router_hard_model if mode == "deep" else settings.router_easy_model
    system_prompt = f"{_BASE_SYSTEM_PROMPT}\n\n{_MODE_PROMPTS[mode]}" + (
        f"\n\n{memory_context}" if memory_context else ""
    )

    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the currently selected knowledge base for relevant passages."""
        logger.info("tool search_knowledge_base called kb_slug=%s mode=%s query=%r", kb_slug, mode, query)
        docs = _traced_search(trace, kb_slug, query, _MODE_K[mode])
        if not docs:
            logger.warning("tool search_knowledge_base found nothing kb_slug=%s query=%r", kb_slug, query)
            return "No relevant passages found in this knowledge base."
        return "\n\n---\n\n".join(f"[{citations.add(doc)}] ({source_label(doc)})\n{doc.page_content}" for doc in docs)

    @tool
    def list_kb_documents_tool() -> str:
        """List the documents/filings actually present in the currently selected knowledge base."""
        docs = list_kb_documents(kb_slug)
        if not docs:
            return "This knowledge base has no documents."
        return "\n".join(f"- {d['filename']}" for d in docs)

    return create_deep_agent(
        model=get_model(model_name),
        tools=[search_knowledge_base, list_kb_documents_tool],
        system_prompt=system_prompt,
        backend=FilesystemBackend(root_dir=str(SKILLS_DIR)),
        skills=["/"],
    )
