# memory

Cross-cutting long-term memory (not an agent itself). Ported from
`AIF-Remembrane`'s Mem0 architecture (Extract → Search → Update → Store),
adapted to a sync backend and local embeddings — vector-only (no entity
graph; the Neo4j half was dropped when the repo descoped to a single
DocQA agent). Scoped **per-agent** via `MemoryScope.agent_id` — a no-op
distinction today with only one agent, but a real filter if another agent
is ever added back. `conversation_id` is stored as provenance only, not
filtered.

- `models.py` — `MemoryScope` (user_id + agent_id filter, run_id = tag only),
  `Memory`, `ExtractedFact`, `MemoryOperation`, `MemoryUpdateResult`,
  `ScoredMemory`.
- `chroma_store.py` — vector store. Embeddings from
  `backend.knowledge.retrieval.get_embeddings()` (local MiniLM, free) — not
  OpenRouter. Persisted at `CHROMA_PERSIST_PATH` (`data/chroma/`, gitignored).
- `pipeline.py` — fact-extraction LLM call (`LLM_MODEL` env var) and context
  synthesis for prompt injection. Few-shot
  examples live as plain text inside the system prompt (not chat-turn
  messages) plus a verbatim-match filter — fixed a real bug where a weak
  model echoed example text as a fabricated fact.
- `manager.py` — `MemoryManager`: `add()` (extract → embed → replace the
  near-identical existing memory if similarity ≥ `DEDUPE_THRESHOLD`, else add —
  no LLM update-decision call), `get_context()`. `get_context()` never raises — a Chroma failure degrades
  to no recall, not a broken chat request.
- `__init__.py` — `get_memory_manager()`, lazy singleton, same pattern as
  `backend.knowledge.retrieval.get_embeddings()`.

Wired into `backend/api/main.py`'s `/chat`: `get_context()`
called before agent construction (result passed to every `make_*_agent()`
as `memory_context`), `add()` fired in a background thread after the
response streams — zero added latency either way.
