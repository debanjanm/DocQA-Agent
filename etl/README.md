# etl

Extract → Transform → Load: gets documents from the web into knowledge bases the agent
can search. Separate from `backend/`: `etl` imports nothing from it (`tests/etl/test_boundaries.py`
enforces that); the backend imports `etl` for the pieces both sides must agree on.

- `extract/` — `download_sec.py`, `download_arxiv.py`: fetch raw files into `data/raw/<source>/`
- `transform/` — `parse.py` (HTML/PDF → Markdown), `build_kb.py` (raw → `data/kbs/<slug>/*.md`)
- `load/` — `loaders.py`, `ingest.py`: split Markdown by section, embed, build FAISS + BM25
- `kb.py`, `paths.py`, `embeddings.py`, `index_store.py` — shared with the backend (KB layout,
  data locations, the embedding model, index format and BM25 tokenizer)
- `common.py` — retrying session, atomic writes, resume ledger, sidecars
- `requirements.txt` — ETL dependencies (the root `requirements.txt` includes it)

Run: `scripts/run_etl.sh extract|transform|load ...`. Full guide: [docs/ETL.md](../docs/ETL.md).
