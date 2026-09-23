# DocQA Agent

Chat with a curated knowledge base. Pick a Knowledge Base, ask questions,
get cited answers — powered by hybrid retrieval and long-term memory of
what you've told it before.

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

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENROUTER_API_KEY
```

## Run

```bash
python -m backend.offline_pipeline.ingest              # build/update FAISS indexes from data/kbs
uvicorn backend.online_pipeline.main:app --reload   # backend on :8000
cd frontend-web && npm install && npm run dev       # frontend on :3000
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

### Pulling in SEC 10-Q filings

```bash
export SEC_EDGAR_CONTACT_EMAIL=you@example.com   # required by SEC EDGAR
python -m backend.offline_pipeline.download_sec_10q
```

Downloads + converts filings to `data/raw/sec_10q/` (scratch, gitignored).
Copy the PDFs you want into `data/kbs/<slug>/` and ingest as usual — raw
downloads aren't picked up automatically.

### Pulling in arXiv papers

```bash
python -m backend.offline_pipeline.download_arxiv --topic "retrieval augmented generation" --count 10
```

Searches arXiv by topic, saves each paper as plain text (native/ar5iv HTML
stripped) or, if no full-text HTML is available, the raw PDF — to
`data/raw/arxiv/<topic>/` (scratch, gitignored). Copy what you want into
`data/kbs/<slug>/` and ingest as usual.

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

Long-term memory of the user, ported from `AIF-Remembrane`'s Mem0-architecture
pipeline (Extract → Search → Update → Store), adapted to a sync backend and
local-first embeddings — vector-only (no entity graph):

1. **Extract** — after each chat turn, an LLM (`LLM_MODEL` env var) pulls durable
   facts from the exchange (preferences, biographical details, corrections)
2. **Search** — embeds each fact (local `sentence-transformers/all-MiniLM-L6-v2`,
   same model `backend/retrieval.py` uses — no OpenRouter embedding cost) and finds
   related existing memories in ChromaDB
3. **Update** — an LLM decides ADD / UPDATE / DELETE / SKIP per fact against what's
   already stored, avoiding duplicate/stale memories
4. **Store** — writes to ChromaDB (`CHROMA_PERSIST_PATH`, scratch, gitignored)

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
  config.py               # router model config
  logging_config.py        # logging setup
  memory/                    # long-term memory (Extract->Search->Update->Store, vector-only)
    manager.py                  # orchestrator, called from main.py before/after each chat turn
    chroma_store.py               # vector store (local embeddings, data/chroma/)
    pipeline.py                     # extraction + update-decision LLM calls, synthesis
    models.py                         # Memory / MemoryScope / ExtractedFact / etc.
  agents/docqa/
    agent.py              # deepagents agent + KB retrieval tool
    router.py              # easy/hard model routing middleware (has an eval:
                            #   python -m backend.agents.docqa.router)
    skills/sec-filing-periods/  # deepagents Agent Skill for cross-quarter comparisons
  offline_pipeline/
    loaders.py               # file-type -> document loader dispatch
    ingest.py                  # incremental ingestion CLI
    download_sec_10q.py          # SEC EDGAR -> data/raw/sec_10q/ (scratch)
    download_arxiv.py            # arXiv search -> data/raw/arxiv/<topic>/ (scratch)
    eval_retrieval.py            # Recall@k/MRR eval against open_ragbench
  online_pipeline/
    main.py   # FastAPI app: /kbs (+ CRUD: create/delete a KB, list/upload/delete
               # its documents, trigger ingest), /conversations, /chat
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
