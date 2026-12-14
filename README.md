# DocQA Agent

[![CI](https://github.com/debanjanm/DocQA-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/debanjanm/DocQA-Agent/actions/workflows/ci.yml)

Chat with a curated knowledge base. Pick a Knowledge Base, ask questions,
get grounded answers with numbered citations (file + page + source link)
— powered by hybrid retrieval and a minimal long-term memory. Choose
**Instant** (fast, one search) or **Deep** (breaks the question down,
searches more, cross-checks every claim) per message.

Stack: `deepagents` (LangGraph) agent, OpenRouter for generation, FastAPI
backend, Streamlit frontend. Hybrid retrieval — FAISS (local, file-based
dense/semantic search) + BM25 (sparse/keyword), merged via Reciprocal Rank
Fusion — with local sentence-transformers embeddings, no external key
needed for retrieval itself. Conversations persist in a local SQLite file
(`data/shonku.db`) — a chat survives a page refresh or a server restart.

A long-term memory layer (`ai/memory/`) runs alongside every chat:
after each turn, an LLM extracts durable facts about the user (name,
preferences, goals) into ChromaDB (local embeddings), and the next reply
gets those facts injected into its system prompt. Fully automatic, no UI
yet to browse or manage stored memories. See "Memory layer" below.

*This was originally a 4-agent platform (Document Q&A, Product
Recommendations, Story Developer, Mystery Generator); descoped to a single,
more heavyweight DocQA agent. Full history in
[docs/PLAN.md](docs/PLAN.md) and [docs/CHANGELOG.md](docs/CHANGELOG.md).*

## Architecture

Component diagram + a representative request-sequence diagram + the real
design decisions and why: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
scripts/run_backend.sh      # creates .venv + installs deps; needs a repo-root .env with OPENROUTER_API_KEY (API on :8000)
scripts/run_frontend.sh     # Streamlit UI (UI on :8501)
scripts/run_etl.sh          # ETL: extract (sec | arxiv) | transform | load — run with no args for usage
```

Each script is idempotent: deps reinstall only when `requirements.txt` or
`etl/requirements.txt` change. Manual equivalent:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# create .env in the repo root with OPENROUTER_API_KEY (variables listed in .env.example)
scripts/run_etl.sh load              # build/update FAISS indexes from data/kbs
uvicorn backend.app.main:app --reload      # backend on :8000
streamlit run frontend/app.py                          # frontend on :8501
```

Other ways in:

- **Docker:** `docker compose -f docker/docker-compose.yml up --build` runs backend and UI
  (see [docker/README.md](docker/README.md)).
- **No server at all:** `python -m examples.ask --kb hr-policies "How many PTO days do I get?"`
  ([examples/](examples/)), or explore step by step in [nbs/](nbs/).

## Ingestion (offline pipeline)

```bash
scripts/run_etl.sh load                     # all KBs, incremental (skips unchanged files)
scripts/run_etl.sh load --kb hr-policies     # just one KB (repeatable: --kb a --kb b)
scripts/run_etl.sh load --rebuild            # wipe + fully re-embed the selected KB(s)
```

Re-embeds only new/changed files (tracked via content hash in
`data/faiss_indexes/<slug>/manifest.json`); removed source files have their
chunks deleted from the index automatically. The BM25 index (`bm25.pkl`,
same directory) has no incremental API and is always rebuilt in full —
cheap, and it means a plain ingest run backfills it for any KB that
predates hybrid search.

Supported source file types: `.md`, `.txt`, `.pdf`, `.docx`.

### ETL: Extract → Transform → Load

Full guide — sources, every option, output files, resume behaviour, troubleshooting:
[docs/ETL.md](docs/ETL.md). Short version below.

The ETL lives in its own top-level package, `etl/`, separate from the `backend/`
that serves chat. Three stages: **extract** raw files into `data/raw/<source>/` →
**transform** parses and cleans them into Markdown in `data/kbs/<slug>/` → **load**
builds the search index (split by section). Extractors share only a small helper
(`etl/common.py`: retrying HTTP session, atomic writes, resume ledger, metadata
sidecars); they retry with backoff, resume on rerun, never leave partial files, and
write a `<doc>.meta.json` sidecar (source URL, period, ...) that travels into chunk
metadata so citations can link back to the original.

#### SEC filings

```bash
export SEC_EDGAR_CONTACT_EMAIL=you@example.com   # required by SEC EDGAR
scripts/run_etl.sh extract sec --tickers AAPL,MSFT --forms 10-Q,10-K \
    --start-year 2025 --end-year 2026                     # raw HTML -> data/raw/sec/
scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q    # clean Markdown -> data/kbs/sec-10q/
scripts/run_etl.sh load --kb sec-10q                   # search index
```

Tickers resolve to CIKs automatically. The downloader only fetches and stores the
original HTML; the `kb` stage turns it into Markdown with the Part/Item outline as
headings. Citations for these filings show the file and section (SEC HTML has no
real pages). Files are named `<YYYY> Q<N> <TICKER>` for 10-Qs
(calendar quarter of the period end — not the company's fiscal quarter),
which the exact-period retrieval filter relies on.

#### arXiv papers

```bash
scripts/run_etl.sh extract arxiv --topic "retrieval augmented generation" --count 10   # raw -> data/raw/arxiv/<topic>/
scripts/run_etl.sh transform --src data/raw/arxiv/retrieval_augmented_generation --kb papers
scripts/run_etl.sh load --kb papers
```

Searches arXiv by topic and saves each paper's full-text HTML (or, if none exists, the
validated PDF) under `data/raw/` (scratch, gitignored); the `kb` stage cleans it.

### Evaluating retrieval quality

Offline batch eval, no LLM and no API key. Lives in top-level `evals/` (it imports `backend` and
`etl`; nothing imports it).

```bash
scripts/run_eval.sh fetch                                         # 20 PDFs + 195 Q&A -> data/raw/docugami/
scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
scripts/run_etl.sh load --kb sec-10q-eval
scripts/run_eval.sh run                                           # Recall@k, MRR, all-sources-covered@k
```

Scores `ai.retrieval.search()` against [Docugami's sec-10-q](https://github.com/docugami/KG-RAG-datasets/tree/main/sec-10-q)
(MIT): did the passages come from the file(s) each answer was written from? Broken down by question
type and table/text. It covers the PDF path, not the SEC HTML path. See [evals/README.md](evals/README.md).

### Retrieval ablation and reranking

```bash
scripts/run_eval.sh ablation        # dense vs BM25 vs hybrid (RRF) vs hybrid + cross-encoder rerank
```

Same 193 questions and metrics as above, one row per retrieval configuration, plus ms per query.
Writes `data/raw/docugami/ablation.md`, a table ready to paste here. The reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`, local, no key) re-scores the fused top 30 and is
off by default; turn it on for the app with `RERANK_ENABLED=true` once the ablation shows it pays.

### Evaluating answers (faithfulness, citations, cost)

```bash
scripts/run_eval.sh answers run --sample 20            # real agent + LLM judge, Instant and Deep; costs tokens
scripts/run_eval.sh answers export-labels --n 50       # judged claims -> CSV to label by hand
scripts/run_eval.sh answers calibrate                  # judge vs your labels: agreement, Cohen's kappa
```

Runs the agent on a fixed sample of sec-10-q questions and splits each answer into claims. An LLM
judge (`EVAL_JUDGE_MODEL`) checks every claim against the passages it cites. Reported per mode:

| metric | meaning |
|---|---|
| correctness | answer vs the dataset's reference answer (judge; 1 / 0.5 / 0) |
| faithfulness | claims supported by the retrieved passages (judge) |
| citation_precision | (claim, citation) pairs where the cited passage supports the claim (judge) |
| citation_recall | claims with at least one supporting citation (judge) |
| citation_coverage / citation_validity | claims with any citation / cited numbers that were really retrieved (no judge) |
| source_precision / source_recall | cited files vs the files the reference answer came from (no judge) |
| p50/p95 latency, searches, tokens, cost | from the request trace (see Observability) |

Writes `data/raw/docugami/answer_report.md` (README-ready tables) and a JSON report with every judged
claim. The judge is only trusted as far as it agrees with a human, so label ~50 claims and report the
kappa next to the numbers. Details: [evals/README.md](evals/README.md).

## Observability

Every chat turn is traced: total latency, each knowledge-base search (query, sources, time), and each
model call (model, input/output tokens, time, cost in USD). Costs use OpenRouter's public per-token
prices, fetched once per process (`PRICING_LOOKUP=false` turns that off; unknown prices show as
unknown, never guessed).

- **In the chat:** a line under the answer, e.g. `4.2s · 3 searches · 4 model calls · 9,812 tokens · $0.0031`.
- **Observability page** in the UI: p50/p95 latency, average tokens and cost per turn, by mode, and recent turns.
- **API:** `GET /traces?limit=&mode=&conversation_id=` and `GET /traces/summary`.
- **On disk:** one JSON line per turn in `data/traces/traces.jsonl` (`TRACE_PATH`, `TRACING_ENABLED`),
  easy to load in pandas. The evals use the same traces, so eval reports carry cost and latency too.

Implemented as a LangChain callback (`ai/observability/`) passed in the run config, so it sees every
model call inside the deepagents graph without touching the agent code; no tracing vendor needed.

## Memory layer

Deliberately minimal, ported from `AIF-Remembrane` and cut down: one LLM call
per turn, vector-only (no entity graph, no LLM update-decision step):

1. **Extract** — after each chat turn, an LLM (`LLM_MODEL` env var) pulls durable
   facts from the exchange (preferences, biographical details, corrections)
2. **Store** — embeds each fact (local `sentence-transformers/all-MiniLM-L6-v2`,
   same model `ai/retrieval.py` uses — no OpenRouter embedding cost); if it's
   near-identical to an existing memory (similarity ≥ `DEDUPE_THRESHOLD`) it
   replaces that memory (newest wins — this is how corrections work), otherwise it's
   added to ChromaDB (`CHROMA_PERSIST_PATH`, scratch, gitignored)

Limit: a contradicting fact that isn't semantically close to the old one leaves
both stored; recall prefers the more recently updated.

At the start of every chat turn, the system prompt gets a
`## Relevant memories about this user` block injected. Storage runs as a
background thread after the response streams, so it adds no latency.

No login exists (single-user by design), so memory is scoped to one fixed
user id, not per-account.

Nothing to run manually — this is wired into `/chat` automatically. No browser UI
yet for viewing/deleting stored memories (see [docs/PLAN.md](docs/PLAN.md)).

## Adding a Knowledge Base

Easiest: the UI's **Knowledge Bases** page — create, upload documents,
click **Ingest now**, delete — no CLI needed.

Or by hand:

1. Create `data/kbs/<slug>/kb.yaml`:
   ```yaml
   name: My Knowledge Base
   description: What this KB covers.
   ```
2. Drop source files (`.md`/`.txt`/`.pdf`/`.docx`) into `data/kbs/<slug>/`.
3. Run `scripts/run_etl.sh load --kb <slug>`.

To build a KB from downloaded web data, use the ETL stages above.

No code changes or backend restart needed — `/kbs` picks up new KBs live
either way.

## Code quality

Black formatting, isort-ordered imports, type hints and Google-style docstrings on every
function, cognitive complexity ≤ 15 and a 400-line file limit, all enforced in CI. See
[CONTRIBUTING.md](CONTRIBUTING.md); run every check locally with `scripts/check.sh`.

## Project structure

```
ai/                         # agent + retrieval + memory; imports etl, never backend
  config.py               # easy/hard model names (instant -> easy, deep -> hard)
  retrieval.py            # query-time search: dense / bm25 / hybrid (RRF), period filter, index cache
  rerank.py               # optional local cross-encoder rerank of the fused candidates
  observability/          # per-request traces: searches, model calls, tokens, cost
    trace.py  callback.py  pricing.py  store.py
  agent/
    agent.py              # deepagents agent + KB retrieval tool
    run.py                # stream_answer() / answer(): run the agent without the web stack
    citations.py          # per-turn [n] numbering + verified Sources footer
    errors.py             # user-facing messages for LLM/provider failures
    skills/sec-filing-periods/  # deepagents Agent Skill for cross-quarter comparisons
  memory/                 # long-term memory (extract + similarity replace, vector-only)
    manager.py            # orchestrator, called from main.py before/after each chat turn
    chroma_store.py       # vector store (local embeddings, data/chroma/)
    pipeline.py           # fact-extraction LLM call + context synthesis
    models.py             # Memory / MemoryScope / ExtractedFact / etc.
backend/                    # serves the API; imports ai + etl, nothing imports it
  app/
    main.py               # FastAPI app: /kbs (+ CRUD: create/delete a KB, list/upload/delete
                          # its documents, trigger load), /conversations, /chat, /traces
    db.py                 # SQLite conversation/message persistence
    logging_config.py     # logging setup
etl/                        # Extract -> Transform -> Load; imports nothing from ai or backend
  extract/
    download_sec.py        # SEC EDGAR -> raw HTML in data/raw/sec/ (resumable)
    download_arxiv.py      # arXiv -> raw HTML (PDF fallback) in data/raw/arxiv/<topic>/
  transform/
    parse.py               # raw HTML/PDF -> clean Markdown (tables, SEC headings, page markers)
    build_kb.py            # data/raw/<source>/ -> data/kbs/<slug>/*.md + sidecars
  load/
    loaders.py             # file-type -> document loader dispatch
    ingest.py              # splits Markdown by section, embeds, builds FAISS + BM25
  kb.py  paths.py  embeddings.py  index_store.py   # contracts shared with ai/
  common.py  logging_config.py  requirements.txt
evals/                      # offline batch evals; imports ai + etl, nothing imports it
  retrieval.py            # Docugami sec-10-q: Recall@k / MRR / all-sources-covered
  ablation.py             # dense vs bm25 vs hybrid vs hybrid+rerank on the same questions
  answers.py              # answer eval: run agent per mode, judge, cost/latency from traces
  answer_metrics.py       # claims, faithfulness, citation precision/recall, source match
  judge.py  calibration.py  # LLM judge; judge-vs-human agreement (Cohen's kappa)
  ragbench.py             # Vectara open_ragbench retrieval eval (parked)
frontend/
  app.py          # Streamlit UI: Chat (KB picker, Instant/Deep) + Knowledge Bases admin + Observability
examples/                   # run search or the agent from the CLI, no backend/UI
  search.py  ask.py       # python -m examples.search | examples.ask --kb <slug> "question"
nbs/                        # notebooks: explore in-process: retrieval, agent modes + tool trace, eval results
docker/
  Dockerfile  docker-compose.yml   # backend + UI containers, data/ mounted from host
docs/
  PLAN.md          # roadmap: done / next / production-readiness phases
  CHANGELOG.md     # terse per-commit index, points back into PLAN.md for detail
  ARCHITECTURE.md  # component + sequence diagrams, key decisions
  ETL.md  # SEC/arXiv download, ingest, retrieval eval: how to run, outputs, troubleshooting
  SEC.md           # what SEC filing data is (hierarchy, sections), what we keep, known limits
  ARXIV.md         # what arXiv data is (IDs, categories, versions, formats), what we keep, known limits
tests/
  ai/  backend/  etl/  evals/  # pytest mirrors the packages; mocked LLM calls, no network
  test_boundaries.py      # enforces the etl <- ai <- backend import layering
data/
  kbs/<slug>/            # KB source files + kb.yaml (ingested)
  raw/                   # scratch downloads, not ingested directly (gitignored)
  chroma/                # generated: memory vector store (gitignored)
  faiss_indexes/<slug>/  # generated: FAISS index + bm25.pkl + manifest.json (gitignored)
  shonku.db              # generated: conversations + messages (gitignored)
  traces/traces.jsonl    # generated: one trace per chat turn (gitignored)
```
