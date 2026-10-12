# DocQA Agent

Chat with a curated knowledge base. Pick a Knowledge Base, ask questions,
get grounded answers with numbered citations (file + page + source link)
— powered by hybrid retrieval and a minimal long-term memory. Choose
**Instant** (fast, one search) or **Deep** (breaks the question down,
searches more, cross-checks every claim) per message.

Stack: `deepagents` (LangGraph) agent, OpenRouter for generation, FastAPI
backend, Next.js frontend. Hybrid retrieval — FAISS (local, file-based
dense/semantic search) + BM25 (sparse/keyword), merged via Reciprocal Rank
Fusion — with local sentence-transformers embeddings, no external key
needed for retrieval itself. Conversations persist in a local SQLite file
(`data/shonku.db`) — a chat survives a page refresh or a server restart.

A long-term memory layer (`backend/memory/`) runs alongside every chat:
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
scripts/run_frontend_next.sh  # optional Next.js UI instead: installs npm deps on first run (UI on :3000)
scripts/run_pipeline.sh     # data pipelines: sec | arxiv | ingest — run with no args for usage
```

Each script is idempotent: deps reinstall only when `requirements.txt` /
`package-lock.json` change. Manual equivalent:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# create .env in the repo root with OPENROUTER_API_KEY (variables listed in .env.example)
python -m backend.offline_pipeline.ingest              # build/update FAISS indexes from data/kbs
uvicorn backend.online_pipeline.main:app --reload      # backend on :8000
cd frontend-web && npm install && npm run dev          # Next.js frontend on :3000
streamlit run frontend/app.py                          # or the Streamlit frontend on :8501
```

## Ingestion (offline pipeline)

```bash
python -m backend.offline_pipeline.ingest                     # all KBs, incremental (skips unchanged files)
python -m backend.offline_pipeline.ingest --kb hr-policies     # just one KB (repeatable: --kb a --kb b)
python -m backend.offline_pipeline.ingest --rebuild            # wipe + fully re-embed the selected KB(s)
```

Re-embeds only new/changed files (tracked via content hash in
`data/faiss_indexes/<slug>/manifest.json`); removed source files have their
chunks deleted from the index automatically. The BM25 index (`bm25.pkl`,
same directory) has no incremental API and is always rebuilt in full —
cheap, and it means a plain ingest run backfills it for any KB that
predates hybrid search.

Supported source file types: `.md`, `.txt`, `.pdf`, `.docx`.

### Data pipelines (one per source)

Each source has its own pipeline; they share only a small helper
(`offline_pipeline/common.py`: retrying HTTP session, atomic writes, resume
ledger, metadata sidecars). Every pipeline retries with backoff, resumes on
rerun (`download_manifest.json`), never leaves partial files, and writes a
`<doc>.meta.json` sidecar (source URL, period, ...) that ingestion merges
into chunk metadata so citations can link back to the original. `--kb <slug>`
writes straight into that KB's folder (created if missing); ingest is still a
separate step.

#### SEC filings

```bash
export SEC_EDGAR_CONTACT_EMAIL=you@example.com   # required by SEC EDGAR
python -m backend.offline_pipeline.download_sec --tickers AAPL,MSFT --forms 10-Q,10-K \
    --start-year 2025 --end-year 2026 --kb sec-filings
python -m backend.offline_pipeline.ingest --kb sec-filings
```

Tickers resolve to CIKs automatically. Filings convert to PDF via headless
Chrome when installed (page numbers in citations); otherwise the cleaned
text is saved as `.txt`. Files are named `<YYYY> Q<N> <TICKER>` for 10-Qs
(calendar quarter of the period end — not the company's fiscal quarter),
which the exact-period retrieval filter relies on.

#### arXiv papers

```bash
python -m backend.offline_pipeline.download_arxiv --topic "retrieval augmented generation" --count 10 --kb papers
```

Searches arXiv by topic, saves each paper as plain text (full-text HTML
stripped) or, if no full-text HTML exists, the validated PDF. Without
`--kb`, output goes to `data/raw/arxiv/<topic>/` (scratch, gitignored).

### Evaluating retrieval quality

```bash
python -m backend.offline_pipeline.eval_retrieval --fetch   # builds data/kbs/ragbench-eval/
python -m backend.offline_pipeline.ingest --kb ragbench-eval
python -m backend.offline_pipeline.eval_retrieval --run      # Recall@k + MRR against ground truth
```

Scores `backend.retrieval.search()` against Vectara's `open_ragbench` benchmark
(real queries + ground-truth relevant papers) — the same FAISS+BM25 hybrid
path every KB uses, not a separate simulation. Defaults to a 50-paper slice
(`MAX_PAPERS` in the script) for a fast/cheap run.

## Memory layer

Deliberately minimal, ported from `AIF-Remembrane` and cut down: one LLM call
per turn, vector-only (no entity graph, no LLM update-decision step):

1. **Extract** — after each chat turn, an LLM (`LLM_MODEL` env var) pulls durable
   facts from the exchange (preferences, biographical details, corrections)
2. **Store** — embeds each fact (local `sentence-transformers/all-MiniLM-L6-v2`,
   same model `backend/retrieval.py` uses — no OpenRouter embedding cost); if it's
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

Easiest: `frontend-web`'s **Knowledge Bases** tab — create, upload documents,
click **Ingest now**, delete — no CLI needed.

Or by hand:

1. Create `data/kbs/<slug>/kb.yaml`:
   ```yaml
   name: My Knowledge Base
   description: What this KB covers.
   ```
2. Drop source files (`.md`/`.txt`/`.pdf`/`.docx`) into `data/kbs/<slug>/`.
3. Run `python -m backend.offline_pipeline.ingest --kb <slug>`.

No code changes or backend restart needed — `/kbs` picks up new KBs live
either way.

## Project structure

```
backend/
  kb.py               # KB registry, scans data/kbs/*/kb.yaml
  retrieval.py         # hybrid FAISS+BM25 search (RRF merge), local embeddings
  db.py                 # SQLite conversation/message persistence
  config.py               # easy/hard model names (instant -> easy, deep -> hard)
  logging_config.py        # logging setup
  memory/                    # long-term memory (Extract->Search->Update->Store, vector-only)
    manager.py                  # orchestrator, called from main.py before/after each chat turn
    chroma_store.py               # vector store (local embeddings, data/chroma/)
    pipeline.py                     # extraction + update-decision LLM calls, synthesis
    models.py                         # Memory / MemoryScope / ExtractedFact / etc.
  agents/docqa/
    agent.py              # deepagents agent + KB retrieval tool
    citations.py           # per-turn [n] numbering + verified Sources footer
    skills/sec-filing-periods/  # deepagents Agent Skill for cross-quarter comparisons
  offline_pipeline/
    loaders.py               # file-type -> document loader dispatch
    ingest.py                  # incremental ingestion CLI
    common.py                    # shared by the pipelines: retry session, atomic write, manifest, sidecar
    download_sec.py              # SEC EDGAR pipeline (ticker->filings->PDF/text, resumable)
    download_arxiv.py            # arXiv pipeline (HTML->text, PDF fallback, resumable)
    eval_retrieval.py            # Recall@k/MRR eval against open_ragbench
  online_pipeline/
    main.py   # FastAPI app: /kbs (+ CRUD: create/delete a KB, list/upload/delete
               # its documents, trigger ingest), /conversations, /chat
frontend/
  app.py          # Streamlit UI: Chat (KB picker, Instant/Deep) + Knowledge Bases admin
frontend-web/
  app/          # Next.js app router: page.tsx (Suspense wrapper) -> chat-app.tsx (chat,
                #   all state/logic), kbs/page.tsx (Knowledge Base admin tab)
  components/   # source-picker (KB picker), conversation-history, chat-messages,
                #   chat-input, top-nav, kb-list, kb-detail, kb-create-dialog,
                #   ui/ (shadcn primitives)
  lib/          # api.ts (fetch wrappers + the SSE streamChat() client), types.ts
docs/
  PLAN.md          # roadmap: done / next / production-readiness phases
  CHANGELOG.md     # terse per-commit index, points back into PLAN.md for detail
  ARCHITECTURE.md  # component + sequence diagrams, key decisions
tests/
  test_retrieval.py, test_db.py, memory/  # pytest, mocked LLM calls, no network
data/
  kbs/<slug>/            # KB source files + kb.yaml (ingested)
  raw/                   # scratch downloads, not ingested directly (gitignored)
  chroma/                # generated: memory vector store (gitignored)
  faiss_indexes/<slug>/  # generated: FAISS index + bm25.pkl + manifest.json (gitignored)
  shonku.db              # generated: conversations + messages (gitignored)
```
