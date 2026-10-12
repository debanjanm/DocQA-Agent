# backend

FastAPI backend. One deepagents agent (docqa) behind a `/chat` endpoint,
shared retrieval/persistence/memory underneath.

- `core/` — settings and plumbing: `config.py` (model names per think mode:
  `ROUTER_EASY_MODEL` = instant, `ROUTER_HARD_MODEL` = deep), `logging_config.py`
  (`configure_logging(plain=True)` for CLI scripts vs the default for the server),
  `db.py` (SQLite conversation/message persistence, `data/shonku.db`)
- `knowledge/` — `kb.py` (KB registry from `data/kbs/*/kb.yaml`, no restart needed,
  + CRUD for the admin UI) and `retrieval.py` (hybrid FAISS+BM25 search with RRF
  merge; local embeddings via `get_embeddings()`, reused by `memory/`)
- `agents/docqa/` — the agent itself (see its own README)
- `memory/` — long-term memory, consumed by the agent (see its own README)
- `data_pipeline/` — file loaders (`loaders.py`), data-source downloaders
  (`download_sec.py`, `download_arxiv.py`, sharing `common.py`), retrieval eval harness
  (`eval_retrieval.py`) — run manually. `ingest.py`'s `ingest_kb()` is the
  exception — also called directly by `api/main.py`'s `/kbs/{slug}/ingest`
  endpoint, not just the CLI
- `api/main.py` — the FastAPI app itself: `/kbs` (+ CRUD —
  create/delete a KB, list/upload/delete its documents, trigger ingest),
  `/conversations`, `/chat`

Tests: `pytest` from repo root runs `tests/` (mocked LLM calls, no network,
no API cost) — RRF merge/tokenize/period parsing, memory extraction/update
JSON parsing, `MemoryScope` filtering, `db.py` CRUD. `pytest.ini` scopes
default collection to `tests/` only — real-LLM eval scripts
(`data_pipeline/eval_retrieval.py`)
are meant to be run explicitly, not by CI.
