# SEC data: what it is and how we use it

Background on the SEC filings in the `sec-10q` KB. For how to run the downloader see
[ETL.md](ETL.md) (Extract stage). This page describes the general structure of
SEC EDGAR data (from the public EDGAR conventions; SEC publishes no single formal
ontology) and which parts of it this project keeps.

## The hierarchy

```
Company            identified by a CIK; has tickers, an industry code (SIC), a fiscal year-end month
 └─ Filing         identified by an accession number, e.g. 0000320193-25-000057
     │             has: form type, filing date, period end ("report date")
     ├─ Primary document    the 10-Q / 10-K itself (HTML; modern ones are "inline XBRL")
     │    ├─ Sections       fixed layout: Part → Item
     │    └─ Financial statements, with each number also tagged (XBRL)
     └─ Exhibits            certifications, contracts, subsidiary list, XBRL data files
```

- **Company.** The CIK is permanent; tickers can change, and one company can have several.
- **Filing.** The accession number is unique per submission. Its first block is the
  *submitter* (a company or a filing agent), so it is not always the company's own ID.
- **Form type** says what the filing is:

  | Group | Forms |
  |---|---|
  | Periodic reports | **10-K** (annual), **10-Q** (quarterly: Q1 to Q3 only; Q4 is inside the 10-K), 20-F/40-F (foreign issuers) |
  | Current events | 8-K |
  | Proxy | DEF 14A |
  | Registration | S-1, S-3, S-8 |
  | Ownership / insiders | Forms 3, 4, 5, 13D/G, 13F |

- **Amendments** (e.g. `10-Q/A`) are separate filings that correct an earlier one.

## Inside a 10-Q and a 10-K

Both follow a fixed outline, so the same section sits in the same place for every company.

| 10-Q | 10-K |
|---|---|
| **Part I** Item 1 Financial Statements; Item 2 MD&A (management's discussion); Item 3 Market risk; Item 4 Controls | Item 1 Business; 1A Risk Factors; 2 Properties; 3 Legal; 5 Market for stock; 7 MD&A; 7A Market risk; 8 Financial Statements; 9A Controls |
| **Part II** Legal proceedings; Risk factors (updates only); Share repurchases; Exhibits | Parts III and IV: directors, pay, exhibits |

The financial statements are HTML tables. In inline-XBRL filings each number is also
tagged in the markup with a standard concept name (e.g. `Revenues`), a period, a unit
and the company, which is how SEC's structured "company facts" data is produced.

## How things relate

- Company 1 → many Filings; Filing 1 → one primary document + many exhibits.
- A periodic filing covers one period; each period has facts (revenue, assets, ...).
- Filings reference each other: an amendment points at the filing it corrects; a 10-K
  can include material by reference from another filing.
- Companies relate to other entities: subsidiaries (an exhibit lists them), insiders
  (each has their own CIK), auditors.

## What this project keeps

| Level | Kept | Not kept |
|---|---|---|
| Company | ticker; CIK (only to find filings) | industry code, fiscal year-end |
| Filing | form, accession, filing date, period end, source URL (in the `.meta.json` sidecar) | amendment links |
| Document | the full main-document HTML in `data/raw/sec/` (`<YYYY> Q<N> <TICKER>.htm`), and clean Markdown of it in the KB (`.md`) | exhibits |
| Content | Markdown with the Part/Item outline as headings and tables as Markdown tables; chunks split by section | XBRL numbers; exhibits |

At retrieval time each chunk carries `source`, `doc_title`, `chunk_index`, `fiscal_year`,
`fiscal_quarter` and the sidecar fields (`ticker`, `form`, `accession`, `period_end`,
`filing_date`, `source_url`). Answers cite the file and link to `source_url`.

## Known limitation: our "quarter" is a calendar quarter

`fiscal_quarter` and the `Q<N>` in the file name are the **calendar** quarter of the
period end date. Companies number quarters by their own fiscal year, which often differs.
Example: a company whose fiscal year ends in September has a quarter ending in December,
which it calls its fiscal Q1, but we label it `Q4` of the previous calendar year. A user
asking for "Q1 2025" in fiscal terms can therefore be matched to a different period than
meant. The exact-period search filter reads the year and quarter from the question and
compares them to these calendar labels, so it inherits the mismatch.

## Possible improvements (not built)

- **Exact numbers from XBRL:** SEC publishes tagged facts as structured data; revenue or
  net income could come from there instead of the model reading a table.
- **Fiscal period from the filing:** the XBRL data carries the company's own fiscal year
  and fiscal period, which would remove the calendar-label mismatch above.
