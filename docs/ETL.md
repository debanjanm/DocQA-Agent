# ETL: Extract → Transform → Load

How documents get from a source into a knowledge base (KB) the agent can search.
The ETL is its own top-level package, `etl/`. It imports nothing from `backend/` (a test
enforces this); the backend imports `etl` for the few things both sides must agree on.
Run it through `scripts/run_etl.sh` (it builds the venv on first use) or call the modules
directly with `python -m etl.<stage>.<module>`.

```
 source        EXTRACT                TRANSFORM                  LOAD                  chat
 (SEC/arXiv) → data/raw/<source>/ →  data/kbs/<slug>/       →  data/faiss_indexes/ → search tool
               raw HTML/PDF +        clean .md +                chunk by section →     (backend)
               .meta.json            .meta.json                 embed → FAISS + BM25
               etl/extract/          etl/transform/             etl/load/
```

Three stages, each rerunnable on its own. The Markdown between Transform and Load is a saved
staging layer, so a new Load target (another chunker, embeddings, a graph) reads the same
Markdown without re-parsing or refetching:

1. **Extract** (`etl/extract/`): get the original files from the web and store them untouched
   in `data/raw/<source>/`. Nothing is parsed here.
2. **Transform** (`etl/transform/`): parse and clean each raw file into Markdown inside a
   knowledge base folder, `data/kbs/<slug>/`. A parser fix is a rerun with `--force`; nothing
   is refetched.
3. **Load** (`etl/load/`): split the Markdown by section and build the search indexes.
   Chunking, embeddings and indexing are Load choices; the Markdown holds no retrieval decisions.

```bash
scripts/run_etl.sh extract sec --tickers AAPL --start-year 2025 --end-year 2025   # 1. raw -> data/raw/sec/
scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q                      # 2. clean .md -> data/kbs/sec-10q/
scripts/run_etl.sh load --kb sec-10q                                              # 3. search index
```

## What is shared with the backend

Load writes what search reads, so these live in `etl/` and the backend imports them:

| Module | Contract |
|---|---|
| `etl/paths.py` | where `data/raw`, `data/kbs` and `data/faiss_indexes` are |
| `etl/kb.py` | KB folder layout, registry and create/delete/upload (also used by the API) |
| `etl/embeddings.py` | the embedding model, used for chunks at Load time and for queries at search time |
| `etl/index_store.py` | index file format and location, and the BM25 tokenizer |

The backend's `search()` (`backend/knowledge/retrieval.py`) keeps only query-time logic: the
exact-period filter, rank fusion, and the in-memory index cache.

## Where to change things (swap points)

| Want to change | Where | Then rerun |
|---|---|---|
| a source (new site, new fields) | `etl/extract/` (new module) | that extractor |
| HTML or PDF parsing (e.g. Docling, MarkItDown) | `etl/transform/parse.py` (`html_to_markdown`, `pdf_to_markdown`; PDFs must keep emitting `<!-- page N -->` markers) | `transform --force`, then `load` |
| chunking | `etl/load/ingest.py` (`_split_markdown`, `SPLITTER`) | `load --rebuild` |
| embedding model | `etl/embeddings.py` | `load --rebuild` |
| a new retrieval index (e.g. graph) | new loader in `etl/load/` reading `data/kbs/` | that loader |

The extractors share only `etl/common.py` (retrying HTTP session, atomic writes, resume
ledger, sidecar helpers).

---

## Extract: SEC filings (`etl/extract/download_sec.py`)

What the SEC data is (company, filing, sections, fiscal-quarter caveat) is explained in
[SEC.md](SEC.md); this section is how to run the downloader.

Fetch and store only: look up filings on SEC EDGAR and save each original filing
HTML, with a small metadata file. No conversion.

### Where the data comes from

SEC EDGAR, the SEC's free public filing database. Three requests, all to `sec.gov`:

| Step | URL | Gives |
|---|---|---|
| Ticker → company ID | `https://www.sec.gov/files/company_tickers.json` | CIK for every ticker |
| List filings | `https://data.sec.gov/submissions/CIK<10-digit cik>.json` | recent filings, plus links to files for older ones: form type, filing date, period end, main document name, accession number |
| The filing | `https://www.sec.gov/Archives/edgar/data/<cik>/<accession>/<document>.htm` | the original filing HTML |

SEC requires a real contact email in the `User-Agent` header and asks for at most
10 requests/second. The script sends `DocQA-Agent research tool <email>` and pauses
0.25 s between requests.

The file naming (`2025 Q1 AAPL`) and the default company list (AAPL, AMZN, INTC,
MSFT, NVDA) follow Docugami's MIT-licensed
[KG-RAG-datasets / sec-10-q](https://github.com/docugami/KG-RAG-datasets/tree/main/sec-10-q).
That repo also publishes a human-reviewed question-and-answer set
(`data/v1/qna_data.csv`) that could serve as an evaluation set later; it is not
used by this project today.

### Run

```bash
# once: put your email in the repo-root .env
SEC_EDGAR_CONTACT_EMAIL=you@example.com

scripts/run_etl.sh extract sec --tickers AAPL,AMZN,INTC,MSFT,NVDA --forms 10-Q \
    --start-year 2025 --end-year 2026
scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q
scripts/run_etl.sh load --kb sec-10q
```

Try one ticker and one year first (`--tickers AAPL --start-year 2025 --end-year 2025`,
about 3 filings).

| Option | Meaning | Default |
|---|---|---|
| `--tickers` | Comma-separated tickers | AAPL,AMZN,INTC,MSFT,NVDA |
| `--forms` | Form types, e.g. `10-Q,10-K` (exact match, so `10-Q/A` is not included) | `10-Q` |
| `--start-year`, `--end-year` | Filter on the **period end** year | 2025, 2026 |

### What it writes

For each filing, in `data/raw/sec/`:

| File | Content |
|---|---|
| `2025 Q1 AAPL.htm` | the original filing HTML, unchanged |
| `2025 Q1 AAPL.meta.json` | `source_url`, `ticker`, `form`, `accession`, `period_end`, `filing_date`, `fiscal_year`, and `fiscal_quarter` (10-Q only) |
| `download_manifest.json` | one entry per accession: `ok` (file, URL, sha256, time) or `failed` (error, time) |

Naming: `<YYYY> Q<N> <TICKER>.htm` for 10-Q, `<YYYY> <FORM> <TICKER>.htm` for others
(e.g. `2025 10-K AAPL.htm`). The year and quarter in the name are what the
exact-period search filter reads, so keep the names. Caveat: `Q<N>` is the
**calendar** quarter of the period end, not the company's fiscal quarter.

### Behaviour

- **Resumable:** a rerun skips filings already in the manifest whose file still exists.
  Failed ones are retried. To refetch one filing, delete its `.htm` file.
- **Retries:** transient errors (429, 5xx, timeouts) retry up to 5 times with
  backoff, honoring `Retry-After`.
- **Safe writes:** files are written via a temp file and renamed, so a crash never
  leaves a half-written filing.
- **One bad filing doesn't stop the run:** it's logged, recorded as failed, and the
  run continues. Responses under 1000 bytes (error pages) count as failures.
- **No page numbers in citations:** SEC HTML has no real pages. After the KB stage,
  answers cite the file and the section (e.g. `Item 2. Management's Discussion`) and
  link to `source_url`.

### Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `SEC_EDGAR_CONTACT_EMAIL not set` | add it to `.env` (or export it) |
| HTTP 403 | SEC rejected the User-Agent: use a real, valid email |
| `Unknown ticker(s): ...` | ticker isn't in SEC's current list; check spelling |
| 0 filings for a ticker | no matching forms in that year range; widen the years |
| Chat says the KB isn't indexed | run the `transform` and `load` stages for that slug |

---

## Extract: arXiv papers (`etl/extract/download_arxiv.py`)

What arXiv data is (IDs, categories, versions, formats) and what we keep from it is in
[ARXIV.md](ARXIV.md); this section is how to run the downloader.

Fetch and store papers found by a topic search, into `data/raw/arxiv/<topic>/`.

```bash
scripts/run_etl.sh extract arxiv --topic "retrieval augmented generation" --count 10
scripts/run_etl.sh transform --src data/raw/arxiv/retrieval_augmented_generation --kb papers
scripts/run_etl.sh load --kb papers
```

- **Source:** the arXiv API (via the `arxiv` library) for the search, then the paper:
  full-text HTML from `arxiv.org/html/<id>`, else `ar5iv.labs.arxiv.org/html/<id>`,
  else the PDF. The raw HTML is saved as `.html`; pages under 20,000 characters or that
  look like an abstract or "no HTML" stub fall back to the PDF.
- **Writes:** `<id>_<Title>.html` or `.pdf`, a `.meta.json` sidecar (`source_url`,
  `arxiv_id`, `title`, `authors`, `published`) and the same `download_manifest.json`
  ledger as SEC (resumable, retries, atomic writes, PDF validated by its header).
- The topic becomes the folder name, e.g. `data/raw/arxiv/retrieval_augmented_generation/`.

*Status: not yet reviewed in the one-pipeline-at-a-time cleanup (SEC is done).*

---

## Transform (`etl/transform/build_kb.py`, `parse.py`)

The Transform stage: turns a raw folder into clean Markdown inside a knowledge base. Creates the KB if the
slug doesn't exist. Raw files are never modified.

```bash
scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q            # build what isn't built yet
scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q --force    # rebuild everything
```

For each raw `.htm`, `.html` or `.pdf` it writes `<name>.md` and `<name>.meta.json` (the
raw sidecar plus `raw_file`) into `data/kbs/<slug>/`, and records progress in
`build_manifest.json` (so reruns skip finished files and failures are listed).

**HTML to Markdown** (BeautifulSoup + markdownify):
- drops scripts, styles, hidden elements and SEC inline-XBRL header blocks;
- arXiv pages: keeps only the paper (`<article>`), dropping the site's navigation,
  "report issue" dialog and table of contents; each formula is kept once as `$TeX$`
  (not as rendered MathML plus TeX), and equation tables become plain lines;
- tables become Markdown tables: empty spacer cells are dropped, stray `$`, `%` and `)`
  cells are glued to their number (`$95,359`, `(1,200)`), and the first row is the header;
- **SEC filings only:** the `PART` / `Item` outline is promoted to headings
  (`# PART I`, `## Item 1A. Risk Factors`), since in the HTML those are bold text, not
  heading tags. Lines inside tables and in the middle of sentences are left alone.

**PDF to Markdown** (`pypdf`): text per page, each page preceded by `<!-- page N -->`.
Load turns the markers back into page numbers, so PDF citations keep `p.N`. No headings
are invented, and scanned PDFs without a text layer fail with "no text extracted".

Known limits: SEC table cleanup was written against synthetic fixtures and is untested on
a real filing until one is downloaded; arXiv papers can leave a stray footnote line at the
top and keep their long reference lists.

---

## Load (`etl/load/ingest.py`)

Turns `data/kbs/<slug>/` into the search index. Run it after the KB stage or after uploading files.

```bash
scripts/run_etl.sh load                 # all KBs, incremental
scripts/run_etl.sh load --kb sec-10q    # one KB (repeatable)
scripts/run_etl.sh load --kb sec-10q --rebuild   # wipe and re-embed
```

1. **Load** (`loaders.py`): `.md`, `.txt`, `.pdf`, `.docx`.
2. **Chunk:** Markdown is split by heading (`#`, `##`, `###`) and by `<!-- page N -->`
   marker, then long sections into 800-character pieces with 100 overlap. Each chunk
   gets a `section` (e.g. `PART I > Item 2. MD&A`; a single top heading is treated as
   the document title and left out) and, for PDF-derived text, a `page`. Other file types
   use plain 800/100 chunks. The embedded text is prefixed with the document title and
   section (`[2025 Q1 AAPL | Item 2. MD&A]`) so exact-document and section queries work.
3. **Metadata:** `source`, `kb_slug`, `chunk_index`, `doc_title`, `section`, `page`; `fiscal_year` and
   `fiscal_quarter` parsed from names like `2025 Q1 AAPL`; and everything in the
   document's `.meta.json` sidecar (e.g. `source_url`) except those reserved keys.
4. **Embed + index:** local sentence-transformers model into FAISS (meaning) and BM25
   (keywords). Output: `data/faiss_indexes/<slug>/` (generated, gitignored).
5. **Incremental:** a per-KB `manifest.json` stores each file's content hash. Only new
   or changed files are re-embedded, removed files' chunks are deleted. The BM25 index
   is always rebuilt in full (cheap). Use `--rebuild` after changing how documents are
   built or chunked (the section-aware chunking above needed one).

A KB with no ingestible files is skipped (no index), so chat on it reports "not indexed".

---

## Retrieval evaluation (`backend/evals/eval_retrieval.py`, parked)

Scores `search()` (Recall@k, MRR) against Vectara's `open_ragbench`. It evaluates the backend's search, so it lives in `backend/evals/` for now; its final design is still to be decided. Run on demand:

```bash
python -m backend.evals.eval_retrieval --fetch   # builds data/kbs/ragbench-eval/
scripts/run_etl.sh load --kb ragbench-eval
python -m backend.evals.eval_retrieval --run
```
