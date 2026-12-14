"""SEC EDGAR filings extractor: ticker -> CIK -> filing list -> raw filing HTML.

Fetch and store only, into data/raw/sec/. Turning the HTML into clean Markdown is the
transform stage's job (etl/transform/build_kb.py).
Files are named "<YYYY> Q<N> <TICKER>.htm" for 10-Q ("Q" = calendar quarter of
the period end, not the company's fiscal quarter) and "<YYYY> <FORM> <TICKER>.htm"
for other forms — retrieval's exact-period filter relies on that naming. Each
file gets a <name>.meta.json sidecar (source URL, period, ...) that carries into
chunk metadata, and a download_manifest.json ledger so reruns resume instead of
refetching.

Run:
    export SEC_EDGAR_CONTACT_EMAIL=you@example.com   # required by SEC
    scripts/run_etl.sh extract sec --tickers AAPL,MSFT --forms 10-Q,10-K --start-year 2025 --end-year 2026
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import requests

from etl.common import Manifest, atomic_write, make_session, write_sidecar
from etl.config import get_etl_settings
from etl.logging_config import configure_logging
from etl.paths import RAW_DIR

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

OUTPUT_DIR = RAW_DIR / "sec"
RATE_LIMIT_SEC = 0.25  # SEC allows 10 req/s; stay well under
MIN_FILING_BYTES = 1000  # smaller than this is an error page, not a filing
DEFAULT_TICKERS = "AAPL,AMZN,INTC,MSFT,NVDA"


# ── Parsing EDGAR submissions ────────────────────────────────────────────────


def calendar_quarter(date_str: str) -> int:
    """Calendar quarter (1-4) of a YYYY-MM-DD date."""
    return (int(date_str.split("-")[1]) - 1) // 3 + 1


def _period_end(block: dict, i: int) -> str:
    """reportDate, else a YYYYMMDD in the primary doc's name, else the filing date."""
    report_dates = block.get("reportDate", [])
    if i < len(report_dates) and report_dates[i]:
        return report_dates[i]
    docs = block.get("primaryDocument", [])
    if i < len(docs) and docs[i]:
        m = re.search(r"(\d{4})(\d{2})(\d{2})", docs[i])
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return block["filingDate"][i]


def parse_filings(block: dict, ticker: str, cik: str, forms: set[str], start_year: int, end_year: int) -> list[dict]:
    """Parse one EDGAR submissions block into filing records.

    The block is the 'recent' dict or an archived file's top level; both have the same
    parallel-array shape.
    """
    filings = []
    for i, form in enumerate(block.get("form", [])):
        if form not in forms:
            continue
        period_end = _period_end(block, i)
        year = int(period_end.split("-")[0])
        if not start_year <= year <= end_year:
            continue
        filings.append(
            {
                "accession": block["accessionNumber"][i].replace("-", ""),
                "filing_date": block["filingDate"][i],
                "period_end": period_end,
                "primary_doc": block["primaryDocument"][i],
                "cik": cik,
                "ticker": ticker,
                "form": form,
                "year": year,
                "quarter": calendar_quarter(period_end),
            }
        )
    return filings


def fetch_filings(
    session: requests.Session, cik: str, ticker: str, forms: set[str], start_year: int, end_year: int
) -> list[dict]:
    """Collect a company's filings of the given forms and year range from EDGAR."""
    resp = session.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
    resp.raise_for_status()
    data = resp.json()["filings"]

    found = parse_filings(data["recent"], ticker, cik, forms, start_year, end_year)
    for file_info in data.get("files", []):  # older filings live in archived blocks
        time.sleep(RATE_LIMIT_SEC)
        try:
            r = session.get(f"https://data.sec.gov/submissions/{file_info['name']}")
            r.raise_for_status()
            found += parse_filings(r.json(), ticker, cik, forms, start_year, end_year)
        except (requests.RequestException, ValueError) as exc:
            logger.warning("  could not fetch archived block %s: %s", file_info.get("name"), exc)

    unique = {f["accession"]: f for f in found}
    return sorted(unique.values(), key=lambda f: f["period_end"])


# ── Fetching ─────────────────────────────────────────────────────────────────


def lookup_ciks(session: requests.Session, tickers: list[str]) -> dict[str, str]:
    """Map tickers to zero-padded CIKs using EDGAR's company_tickers.json."""
    resp = session.get("https://www.sec.gov/files/company_tickers.json")
    resp.raise_for_status()
    by_ticker = {row["ticker"].upper(): f"{row['cik_str']:010d}" for row in resp.json().values()}
    missing = [t for t in tickers if t not in by_ticker]
    if missing:
        raise SystemExit(f"Unknown ticker(s): {', '.join(missing)}")
    return {t: by_ticker[t] for t in tickers}


def output_stem(filing: dict) -> str:
    """File name stem for a filing, e.g. '2023 Q2 NVDA' or '2023 10-K AAPL'."""
    label = f"Q{filing['quarter']}" if filing["form"] == "10-Q" else filing["form"]
    return f"{filing['year']} {label} {filing['ticker']}"


def filing_url(filing: dict) -> str:
    """EDGAR archive URL of a filing's primary document."""
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(filing['cik'])}/"
        f"{filing['accession']}/{filing['primary_doc']}"
    )


def process_filing(session: requests.Session, filing: dict, out_dir: Path, manifest: Manifest) -> bool:
    """Download one filing into `out_dir` and record it; returns True on success."""
    url = filing_url(filing)
    try:
        resp = session.get(url)
        resp.raise_for_status()
        if len(resp.content) < MIN_FILING_BYTES:
            raise ValueError(f"response is only {len(resp.content)} bytes, not a filing")
        out_path = out_dir / f"{output_stem(filing)}.htm"
        atomic_write(out_path, resp.content)
        write_sidecar(
            out_path,
            {
                "source_url": url,
                "ticker": filing["ticker"],
                "form": filing["form"],
                "accession": filing["accession"],
                "period_end": filing["period_end"],
                "filing_date": filing["filing_date"],
                "fiscal_year": filing["year"],
                **({"fiscal_quarter": filing["quarter"]} if filing["form"] == "10-Q" else {}),
            },
        )
        manifest.record_ok(filing["accession"], out_path.name, url, resp.content)
        return True
    except Exception as exc:  # one bad filing must not stop the run
        logger.error("  FAILED %s: %s", output_stem(filing), exc)
        manifest.record_failed(filing["accession"], url, str(exc))
        return False


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description="Download SEC filings as raw HTML, with resume.")
    parser.add_argument("--tickers", default=DEFAULT_TICKERS, help="Comma-separated tickers.")
    parser.add_argument("--forms", default="10-Q", help="Comma-separated form types, e.g. 10-Q,10-K.")
    parser.add_argument("--start-year", type=int, default=2025)
    parser.add_argument("--end-year", type=int, default=2026)
    args = parser.parse_args()

    email = get_etl_settings().sec_edgar_contact_email
    if not email:
        sys.exit("SEC_EDGAR_CONTACT_EMAIL not set — SEC blocks requests without a contact email in the User-Agent.")

    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    session = make_session(f"DocQA-Agent research tool {email}")
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    forms = {f.strip() for f in args.forms.split(",") if f.strip()}
    ciks = lookup_ciks(session, tickers)
    manifest = Manifest(out_dir)

    ok = skipped = failed = 0
    for ticker, cik in ciks.items():
        filings = fetch_filings(session, cik, ticker, forms, args.start_year, args.end_year)
        logger.info("%s: %d filings", ticker, len(filings))
        for i, filing in enumerate(filings, 1):
            if manifest.is_done(filing["accession"]):
                skipped += 1
                continue
            logger.info("  [%d/%d] %s", i, len(filings), output_stem(filing))
            if process_filing(session, filing, out_dir, manifest):
                ok += 1
            else:
                failed += 1
            time.sleep(RATE_LIMIT_SEC)

    logger.info("done: %d new, %d already done, %d failed -> %s", ok, skipped, failed, out_dir)
    logger.info("next: scripts/run_etl.sh transform --src %s --kb <slug>", out_dir)


if __name__ == "__main__":
    main()
