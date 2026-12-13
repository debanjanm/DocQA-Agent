# backend

FastAPI service around the `ai/` layer. It owns HTTP, persistence and process setup; the
agent, retrieval and memory logic live in `ai/`, the data pipeline in `etl/`.

- `app/main.py` — the FastAPI app: `/kbs` (+ CRUD: create/delete a KB, list/upload/delete
  its documents, trigger ingest via `etl.load.ingest.ingest_kb`), `/conversations`, `/chat`
- `app/db.py` — SQLite conversation/message persistence (`data/shonku.db`)
- `app/logging_config.py` — `configure_logging(plain=True)` for CLI scripts vs the
  default for the server

Run with `scripts/run_backend.sh` (or `uvicorn backend.app.main:app --reload`).

Tests: `pytest` from repo root runs `tests/` (mocked LLM calls, no network, no API cost).
`pytest.ini` scopes default collection to `tests/` only; the offline evals in top-level
`evals/` are run explicitly (`scripts/run_eval.sh`), not by CI.
