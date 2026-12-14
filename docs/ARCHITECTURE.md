# Architecture

A single-agent app now (see `PLAN.md`'s descope note) — one component
diagram, one request-sequence diagram. Decision rationale and bug writeups
live in [PLAN.md](PLAN.md)'s Done section — linked below, not duplicated.

## Component diagram

```mermaid
flowchart TD
    FW["frontend (Streamlit)"]

    subgraph Backend["FastAPI (backend/app/main.py)"]
        API["/chat, /conversations, /kbs"]
    end

    DB["backend/app/db.py (SQLite)"]

    subgraph AI["ai/ (agent, retrieval, memory)"]
        DocQA["agent/ (deepagents docqa)"]
        Retrieval["retrieval.py (FAISS+BM25 RRF)"]
        Memory["memory/ (extract + similarity replace, vector-only)"]
    end

    subgraph External
        OR[OpenRouter]
        Chroma[(ChromaDB)]
        FAISS[(FAISS, local files)]
    end

    FW --> API
    API --> DocQA
    API --> DB

    DocQA --> Retrieval
    Retrieval --> FAISS

    DocQA --> Memory
    Memory --> Chroma

    DocQA --> OR
```

## Request sequence — docqa hybrid RAG + memory

```mermaid
sequenceDiagram
    participant U as User
    participant F as frontend
    participant M as main.py (/chat)
    participant Mem as MemoryManager
    participant A as docqa agent
    participant R as retrieval.search()
    participant OR as OpenRouter

    U->>F: sends message
    F->>M: POST /chat {conversation_id, message, mode: instant|deep}
    M->>M: db.append_message, load history
    M->>Mem: get_context(message, scope)
    Mem-->>M: "## Relevant memories..." block
    M->>A: make_kb_agent(memory_context)
    A->>R: search_knowledge_base(query)
    R->>R: FAISS dense + BM25 sparse -> RRF merge -> period filter
    R-->>A: passages numbered [n] (file, page)
    A->>OR: generate answer citing [n]
    OR-->>A: streamed tokens
    A-->>F: SSE stream
    M->>F: Sources footer (cited [n] verified against retrieved passages)
    M->>M: db.append_message (assistant)
    M->>Mem: background thread: extract facts -> replace-or-add
```

## Key decisions (why, not what — full detail in PLAN.md's Done section)

- **Hybrid retrieval (FAISS + BM25 via RRF)**, not dense-only — a real
  wrong-company regression BM25 alone would've also gotten wrong without
  stopword filtering. See PLAN.md's "Hybrid retrieval" entry.
- **Period-exact metadata filter** for SEC filings — dense embeddings can't
  tell apart two quarters of near-identical MD&A boilerplate. See PLAN.md's
  "adjacent-quarter ambiguity" entry.
- **Citations are numbered and verified server-side** — the model cites `[n]`
  against numbered retrieved passages; `CitationLog.footer()` builds the
  Sources list from what was actually retrieved and flags unknown numbers, so a
  hallucinated citation shows up as "unverified" instead of looking real.
- **Instant/Deep is a user choice, not a heuristic** — one agent, two
  configurations (model, passages per search, prompt); deep research later is
  a third value, not a new system.
- **One pipeline per data source**, sharing only a small retry/atomic-write/
  resume helper — sources differ too much (EDGAR JSON + HTML→PDF vs arXiv API +
  HTML/PDF) for a unified adapter framework to pay off.
- **Memory kept vector-only (ChromaDB), no entity graph, no LLM update step** — the app was
  descoped to a single agent, which made cross-agent graph-expanded recall
  moot; ChromaDB alone already covers the Extract→Search→Update→Store loop.
  See PLAN.md's descope note.
- **SQLite, not Postgres** — single-user demo app, no concurrent-write
  contention at this scale. Revisit only if that stops being true.

## Observability and evaluation

- **Tracing** (`ai/observability/`): a `Trace` per request collects a span per knowledge-base search
  and an `LLMCall` per model call (tokens, latency, cost). Model calls are captured by a LangChain
  callback passed in the run config, so it sees every call inside the deepagents graph without
  touching the graph. Traces go to a JSONL log, the chat stream (one SSE event before `[DONE]`) and
  `GET /traces`. Cost comes from OpenRouter's public price list; unknown prices stay unknown.
- **Evals** (`evals/`) reuse the same pieces: retrieval metrics on `search()` (`retrieval.py`),
  strategy ablation (`ablation.py`), and answer-level quality with an LLM judge plus cost and latency
  from traces (`answers.py`), with a human-calibration step for the judge (`calibration.py`).

## Where the real bugs are

Not restating them here — [PLAN.md](PLAN.md)'s Done section already has the
full writeups (root cause, fix, how it was reverified) for: the BM25
stopword regression, the memory few-shot-leak bug, and the memory
global-vs-per-agent scoping revert.
