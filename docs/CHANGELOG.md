# Changelog

Format loosely follows [Keep a Changelog](https://keepachangelog.com/). No
version tags yet — this project doesn't cut releases, so entries are grouped
by commit instead. Full engineering narrative (why, what broke, what got
verified live) stays in [PLAN.md](PLAN.md) — this file is the terse index.

## [Unreleased]

### Added
- Observability (`ai/observability/`): a trace per chat turn with latency, every search (query,
  sources, time) and every model call (tokens, time, USD cost from OpenRouter's public prices), via a
  LangChain callback. Written to `data/traces/traces.jsonl`, sent to the UI as a line under each
  answer, shown on a new Observability page, and served at `GET /traces` and `GET /traces/summary`.
- Answer-level evals (`evals/answers.py`, `evals/answer_metrics.py`, `evals/judge.py`): correctness,
  faithfulness, citation precision/recall/coverage/validity and source precision/recall per mode,
  with p50/p95 latency, tokens and cost from the traces. `evals/calibration.py` exports judged claims
  for hand labelling and reports judge-human agreement and Cohen's kappa.
- Retrieval strategies and reranking: `search(strategy="dense"|"bm25"|"hybrid", rerank=...)`, an
  optional local cross-encoder reranker (`ai/rerank.py`, `RERANK_ENABLED`, off by default) and
  `evals/ablation.py` comparing dense, BM25, hybrid and hybrid + rerank on sec-10-q.

### Changed
- Clean-code standard (see [CONTRIBUTING.md](../CONTRIBUTING.md)): black formatting, isort-rule
  imports, type hints and Google-style docstrings on every function, cognitive complexity ≤ 15
  (complexipy), section dividers in multi-part modules. All enforced in CI except dividers;
  `scripts/check.sh` runs every gate locally. Four over-complex functions split into helpers.
- Restructured to match Agentic-IDP: agent, retrieval, memory and model config moved from
  `backend/` into a new top-level `ai/` package; the FastAPI app, SQLite store and logging setup
  live in `backend/app/`. Layering `etl <- ai <- backend` is enforced by `tests/test_boundaries.py`.
  Tests now mirror the packages (`tests/ai/`, `tests/backend/`, `tests/etl/`, `tests/evals/`).
- CI quality gates: ruff, mypy, bandit, pytest with coverage, pip-audit (advisory) and a
  400-line file limit; `ingest_kb` and the Streamlit `chat_page` split under the complexity limit.

### Added
- `nbs/` notebooks (retrieval, agent Instant vs Deep with tool trace, eval results), `examples/`
  (`python -m examples.search|ask`) and `docker/` (Dockerfile + compose for backend and UI).
  `ai/agent/run.py` holds the agent streaming loop, shared by `/chat`, notebooks and examples.
- `evals/` (top-level, imports `backend` + `etl`, nothing imports it): `evals/retrieval.py` +
  `scripts/run_eval.sh fetch|run`, an offline batch retrieval eval on Docugami's sec-10-q (20 PDFs,
  195 Q&A, no LLM or key). Reports Recall@{1,3,5,10}, MRR and all-sources-covered@k, by question type
  and table/text. First run: Recall@10 98.5%, MRR 0.73, multi-doc all-covered@10 65.6%. The parked
  ragbench script moved to `evals/ragbench.py`. `run --agent` runs the real agent (Instant vs Deep) on a
  sample, logging every search it makes: searches per question, expected files retrieved/cited
- `etl/` package (Extract → Transform → Load) split out of `backend/data_pipeline/`: `etl/extract/`,
  `etl/transform/`, `etl/load/`, importing nothing from `backend/` (guard test). Contracts both
  sides share (`etl/kb.py`, `paths.py`, `embeddings.py`, `index_store.py`) moved into it; the
  backend's `retrieval.py` is query-time only. `scripts/run_pipeline.sh` → `scripts/run_etl.sh
  extract|transform|load`; `docs/DATA_PIPELINES.md` → `docs/ETL.md`; `etl/requirements.txt` split
  out. No index rebuild needed
- KB stage (`build_kb.py` + `parse.py`, `scripts/run_pipeline.sh kb`): parses raw HTML/PDF into clean
  Markdown (tables, SEC Part/Item headings, arXiv page chrome and duplicated formulas removed, PDF
  page markers) inside a KB folder. Downloaders now only fetch raw files into `data/raw/<source>/`
  (the `--kb` option is gone). Ingest splits Markdown by heading and page; chunks carry `section`,
  and citations show it. Existing KBs need `ingest --rebuild`. Adds `beautifulsoup4`, `markdownify`, `lxml`
- `docs/DATA_PIPELINES.md`: guide to the data pipelines (SEC, arXiv, ingest, eval); `docs/SEC.md` and
  `docs/ARXIV.md`: how SEC / arXiv data is structured and what we keep
- Chat failures show a readable message instead of an empty answer (`backend/agents/docqa/errors.py`,
  `error` event in the `/chat` stream, handled by both frontends): KB not indexed, missing/rejected
  API key, out of credits, network, anything else
- Numbered `[n]` citations verified server-side: Sources footer (file, page,
  source URL) appended to every answer; unknown numbers flagged as unverified
- Instant / Deep think toggle (per message) replacing the keyword model router
- SEC (`download_sec.py`, was `download_sec_10q.py`) and arXiv pipelines
  rebuilt: retrying session, atomic writes, resume manifest, metadata sidecars
  merged into chunk metadata at ingest, `--kb` output, ticker→CIK lookup, text
  fallback when Chrome isn't installed
- `python-multipart` in `requirements.txt` (a fresh install couldn't start the
  backend without it)

### Changed
- SEC pipeline is fetch-and-store only: saves the original filing HTML, no Chrome/PDF/text
  conversion (ingest gained an `.htm`/`.html` loader). Citations for SEC filings no longer carry
  page numbers. Filings downloaded as PDFs earlier still ingest as before
- Grouped the loose `backend/` modules: `config.py`, `logging_config.py`, `db.py` → `backend/core/`;
  `kb.py`, `retrieval.py` → `backend/knowledge/`
- Renamed `backend/online_pipeline` → `backend/api`, `backend/offline_pipeline` →
  `backend/data_pipeline`, and the `sec_10q` KB → `sec-10q` (hyphenated like every other
  slug; entries below and in PLAN.md keep the old names as history)
- Streamlit UI restyled Neobrutalist (`frontend/neobrutalism.css` + `.streamlit/config.toml`)
- Streamlit UI restored (`frontend/app.py`, `scripts/run_frontend.sh`; the Next.js launcher is now `run_frontend_next.sh`) rebuilt for the
  single-agent app: Chat with KB picker + Instant/Deep, and a Knowledge Bases
  admin page (create/upload/ingest/delete); `streamlit` back in `requirements.txt`
- Memory is minimal: one LLM call per turn (extraction); a near-identical new
  fact replaces the existing memory instead of a second LLM ADD/UPDATE/DELETE
  decision

### Removed
- Next.js frontend (`frontend-web/`) and `run_frontend_next.sh` — Streamlit is the only UI
- Data Analyst agent (`backend/agents/data_analyst/`) — tabular-data work now
  lives in a separate dedicated repo. Also removed its only touchpoints:
  `/datasets`, `/uploads`, `/charts/{filename}` endpoints, the frontend's
  dataset/CSV picker and chart rendering, and the
  `pandas`/`scikit-learn`/`matplotlib`/`seaborn` dependencies
- Descoped to a single-agent DocQA app (see `PLAN.md`'s Done section) —
  removed the Recommendation, Story Developer, and Mystery Generator agents,
  the memory layer's Neo4j entity-graph half (vector-only now), the legacy
  Streamlit frontend, the frontend's agent-picker, and their only remaining
  data (`data/products/`, `data/mysteries/`, plus already-orphaned
  `data/charts/`/`data/uploads/` from the earlier Data Analyst removal).
  `torch`/`open-clip-torch`/`Pillow`/`neo4j`/`streamlit` dropped from
  `requirements.txt`
- Write-only memory leftovers: `MemoryType`, extracted `entities` (the
  extraction prompt no longer asks for either), unused
  `MemoryManager.search`/`get_all`/`delete_all`, unused `skeleton.tsx`,
  tracked `.DS_Store`

### Added
- `docs/` folder — `PLAN.md` moved here, this changelog added alongside it
- README for every backend component (`docqa`, `recommendation`,
  `story_developer`, `mystery_generator`, `memory`) plus `backend/`,
  `frontend/`, `data/`
- 8-phase production-readiness roadmap in `docs/PLAN.md`, ranked by
  interview signal vs. effort (tests, Docker, CI, security, auth, docs
  polish, deployment)

### Fixed
- `.gitignore` gap: `.env copy`/`.env copy.example` (space, not a dot)
  matched neither the old `.env` nor `.env.*` pattern and held live
  credentials — replaced with a single `.env*` pattern. No secret was ever
  actually committed (confirmed via `git log --diff-filter=A`)

## [da19de3] — 2026-08-26 — "stable version pushed"
Cross-agent memory layer (Extract → Search → Update → Store on ChromaDB +
Neo4j, ported from `AIF-Remembrane`, scoped per-agent), the five (now four)
agents restructured under `backend/agents/`, hybrid FAISS+BM25 retrieval,
SQLite conversation persistence, arXiv/SEC downloaders. Full detail in
`PLAN.md`'s Done section.

## [365833f] — 2026-08-20 — "Structure Updated"
Initial MVP scaffold: FastAPI backend, Streamlit frontend, Document Q&A
agent.

## [711f29f] — 2026-08-07 — "Initial commit"
