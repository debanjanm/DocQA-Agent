# backend

FastAPI backend. One deepagents agent (docqa) behind a `/chat` endpoint,
shared retrieval/persistence/memory underneath. The data side (fetching, cleaning,
indexing documents) is the separate `etl/` package; the backend imports it for the KB
registry (`etl.kb`), the embedding model and the index reader, and for the
`/kbs/{slug}/ingest` endpoint (`etl.load.ingest.ingest_kb`). `etl` never imports `backend`.

- `core/` — settings and plumbing: `config.py` (model names per think mode:
  `ROUTER_EASY_MODEL` = instant, `ROUTER_HARD_MODEL` = deep), `logging_config.py`
  (`configure_logging(plain=True)` for CLI scripts vs the default for the server),
  `db.py` (SQLite conversation/message persistence, `data/shonku.db`)
- `knowledge/retrieval.py` — query-time hybrid FAISS+BM25 search: exact-period filter,
  RRF merge, in-memory index cache. Index format, embedding model and tokenizer come from
  `etl/` so the writer and the reader can't disagree
- `agents/docqa/` — the agent itself (see its own README)
- `memory/` — long-term memory, consumed by the agent (see its own README)
- `evals/eval_retrieval.py` — retrieval eval harness, run manually (parked here; its final
  design is to be decided)
- `api/main.py` — the FastAPI app itself: `/kbs` (+ CRUD —
  create/delete a KB, list/upload/delete its documents, trigger ingest),
  `/conversations`, `/chat`

Tests: `pytest` from repo root runs `tests/` (mocked LLM calls, no network,
no API cost) — RRF merge/tokenize/period parsing, memory extraction/update
JSON parsing, `MemoryScope` filtering, `db.py` CRUD. `pytest.ini` scopes
default collection to `tests/` only — real-LLM eval scripts
(`evals/eval_retrieval.py`)
are meant to be run explicitly, not by CI.
