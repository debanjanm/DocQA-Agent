# ai

The AI layer: the DocQA agent, query-time retrieval and long-term memory. Pure logic,
no web framework. It imports `etl` (KB registry, embedding model, index reader) and is
imported by `backend/` and `evals/`. It never imports `backend` (`tests/test_boundaries.py`
enforces this).

- `config.py` — model names per think mode: `ROUTER_EASY_MODEL` = instant,
  `ROUTER_HARD_MODEL` = deep
- `retrieval.py` — query-time hybrid FAISS+BM25 search: exact-period filter,
  RRF merge, in-memory index cache. Index format, embedding model and tokenizer come from
  `etl/` so the writer and the reader can't disagree
- `agent/` — the agent itself (see its own README)
- `memory/` — long-term memory, consumed by the agent (see its own README)
