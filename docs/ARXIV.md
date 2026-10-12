# arXiv data: what it is and how we use it

Background on the arXiv papers the downloader can put in a KB. For how to run it see
[ETL.md](ETL.md) (Extract stage). This page describes the general structure of
arXiv's data (from arXiv's public conventions) and which parts this project keeps.

## The hierarchy

```
Archive              broad field: cs, math, stat, physics, q-bio, q-fin, eess, econ
 └─ Category         e.g. cs.CL (language), cs.IR (retrieval), stat.ML, cs.LG
     └─ Paper        identified by an arXiv ID, e.g. 2506.06962
         ├─ Versions        v1, v2, v3 ... (each re-submission is a new version)
         ├─ Metadata        title, authors, abstract, dates, categories, DOI, journal ref, license
         └─ Formats         abstract page, PDF, HTML (newer papers), source (LaTeX)
```

- **ID.** New-style IDs are `YYMM.NNNNN` (year, month, sequence number); papers before
  2007 use `archive/YYMMNNN` (e.g. `cs/0112017`). `2506.06962v3` means version 3.
- **Categories.** Every paper has one *primary* category and optional *cross-lists*. The
  category is the closest thing arXiv has to a topic taxonomy.
- **Versions.** The ID stays the same; the `vN` suffix selects a version. Without a
  suffix you get the latest.
- **Formats.** The abstract page (`arxiv.org/abs/<id>`) always exists. The PDF
  (`arxiv.org/pdf/<id>`) nearly always. Full-text HTML (`arxiv.org/html/<id>`) exists
  mainly for recent papers; `ar5iv` is a separate service that renders many older papers.

## Inside a paper

There is no fixed outline (unlike SEC filings). Most papers have: abstract,
introduction, related work, method, experiments, conclusion, references, often with
equations, tables and figures. The structure varies by field and author.

## How things relate

- A paper cites other papers, but arXiv itself holds no citation graph; citations are
  only in each paper's reference list text.
- Papers belong to categories (many-to-many through cross-lists) and have several authors.
- A paper may link to a published journal or conference version (DOI / journal ref).
- **Licensing varies per paper** (several Creative Commons licenses or arXiv's own
  non-exclusive license). Check before redistributing papers outside your own KB.

## What this project keeps

| Level | Kept | Not kept |
|---|---|---|
| Search | the topic string you pass (`--topic`) | categories you searched in |
| Paper metadata (`.meta.json` sidecar) | `source_url` (abs page), `arxiv_id`, `title`, `authors`, `published` (date of v1) | abstract, categories, updated date, DOI, journal ref, license, version number |
| Content | Markdown from the paper's HTML (headings, tables, formulas kept as `$TeX$`), or text from the PDF with page markers | figures; the reference list is kept as plain text |

Retrieval metadata per chunk: `source`, `doc_title`, `chunk_index`, plus the sidecar
fields, plus `section` for HTML-derived papers (e.g. `5 Results > 5.3 Inference Time Cost`). Citations show the section; PDF-derived papers show a page number instead.

## How the downloader gets a paper

1. **Search:** the `arxiv` Python library queries the arXiv API
   (`export.arxiv.org/api/query`), sorted by relevance, returning up to `--count` papers.
   The topic is passed through as an arXiv search query, so standard arXiv syntax such as
   `cat:cs.IR AND abs:"retrieval augmented"` or `au:smith` should also work (not tried here).
2. **Full-text HTML:** try `arxiv.org/html/<id>`, then `ar5iv.labs.arxiv.org/html/<id>`.
   Pages that look like an abstract or "no HTML" stub, or give under 2000 characters of
   text, are rejected.
3. **PDF fallback:** download the paper's PDF and check it really is a PDF.
4. **Store (raw):** write `<id>_<Title>.html` or `.pdf`, a `.meta.json` sidecar and a manifest entry into `data/raw/arxiv/<topic>/`. The KB stage turns it into Markdown.

arXiv's API terms ask for no more than about one request every 3 seconds; the
`arxiv` library's client enforces that delay between API pages. The HTML/PDF downloads
go through the shared retrying session.

## Known limitations

- **Version drift.** The stored `source_url` names the version seen at search time
  (e.g. `...v3`); the HTML fetched is whatever is current at download time. A paper
  revised in between could differ slightly from the link.
- **Checked on two papers only.** Headings, tables and formulas came out clean on both;
  a stray footnote line can remain at the top, and math-heavy or unusual layouts are untested.
- **Little metadata.** Without abstracts or categories we can't filter or label by
  field, and citations can only show the title via the file name.

## Possible improvements (not built)

- Save the **abstract and categories** in the sidecar so retrieval can use them (for
  example, "only cs.IR papers").
- Keep the **reference list** out of the searchable text.
- Prefer HTML over PDF consistently, or record which one a paper came from, so the same
  paper doesn't cite pages in one KB and not in another.
