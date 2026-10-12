"""SEC EDGAR filings pipeline: ticker -> CIK -> filing list -> HTML -> PDF (or text).

Output naming keeps the convention retrieval's period filter relies on:
"<YYYY> Q<N> <TICKER>.pdf" for 10-Q ("Q" = calendar quarter of the period end,
not the company's fiscal quarter), "<YYYY> <FORM> <TICKER>" for other forms.
Each document gets a <name>.meta.json sidecar (source URL, period, ...) that
ingestion merges into chunk metadata, and a download_manifest.json ledger so
reruns resume instead of refetching.

PDF conversion uses headless Chrome when installed; without it the cleaned
filing text is saved as .txt instead (no page numbers in citations then).

Run:
    export SEC_EDGAR_CONTACT_EMAIL=you@example.com   # required by SEC
    python -m backend.offline_pipeline.download_sec --tickers AAPL,MSFT --forms 10-Q,10-K \\
        --start-year 2025 --end-year 2026 --kb sec-filings
"""

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

from backend.logging_config import configure_logging
from backend.offline_pipeline.common import (
    Manifest, atomic_write, html_to_text, looks_like_pdf, make_session,
    resolve_output_dir, write_sidecar,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw" / "sec"
HTML_CACHE_DIR = ROOT / "data" / "raw" / "sec_html"
RATE_LIMIT_SEC = 0.25  # SEC allows 10 req/s; stay well under
MIN_TEXT_CHARS = 500
DEFAULT_TICKERS = "AAPL,AMZN,INTC,MSFT,NVDA"


def _chrome_binary() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                 "microsoft-edge", "brave-browser"):
        if path := shutil.which(name):
            return path
    for path in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ):
        if os.path.exists(path):
            return path
    return None


def calendar_quarter(date_str: str) -> int:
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
    """Parse one EDGAR submissions block (the 'recent' dict or an archived file's
    top level — same parallel-array shape) into filing records."""
    filings = []
    for i, form in enumerate(block.get("form", [])):
        if form not in forms:
            continue
        period_end = _period_end(block, i)
        year = int(period_end.split("-")[0])
        if not start_year <= year <= end_year:
            continue
        filings.append({
            "accession": block["accessionNumber"][i].replace("-", ""),
            "filing_date": block["filingDate"][i],
            "period_end": period_end,
            "primary_doc": block["primaryDocument"][i],
            "cik": cik, "ticker": ticker, "form": form, "year": year,
            "quarter": calendar_quarter(period_end),
        })
    return filings


def fetch_filings(session: requests.Session, cik: str, ticker: str, forms: set[str],
                  start_year: int, end_year: int) -> list[dict]:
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


def lookup_ciks(session: requests.Session, tickers: list[str]) -> dict[str, str]:
    resp = session.get("https://www.sec.gov/files/company_tickers.json")
    resp.raise_for_status()
    by_ticker = {row["ticker"].upper(): f"{row['cik_str']:010d}" for row in resp.json().values()}
    missing = [t for t in tickers if t not in by_ticker]
    if missing:
        raise SystemExit(f"Unknown ticker(s): {', '.join(missing)}")
    return {t: by_ticker[t] for t in tickers}


def output_stem(filing: dict) -> str:
    label = f"Q{filing['quarter']}" if filing["form"] == "10-Q" else filing["form"]
    return f"{filing['year']} {label} {filing['ticker']}"


def filing_url(filing: dict) -> str:
    return (f"https://www.sec.gov/Archives/edgar/data/{int(filing['cik'])}/"
            f"{filing['accession']}/{filing['primary_doc']}")


def html_to_pdf(chrome: str, html_path: Path, pdf_path: Path) -> bool:
    part = pdf_path.with_name(pdf_path.name + ".part")
    cmd = [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
           "--virtual-time-budget=10000", f"--print-to-pdf={part}", f"file://{html_path.resolve()}"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode == 0 and part.exists() and looks_like_pdf(part.read_bytes()):
            os.replace(part, pdf_path)
            return True
        logger.error("  pdf conversion failed: %s", proc.stderr.strip()[:200])
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.error("  pdf conversion failed: %s", exc)
    part.unlink(missing_ok=True)
    return False


def process_filing(session: requests.Session, filing: dict, out_dir: Path, chrome: str | None, manifest: Manifest) -> bool:
    url = filing_url(filing)
    try:
        html_path = HTML_CACHE_DIR / f"{filing['ticker']}_{filing['accession']}.htm"
        if not html_path.exists():
            resp = session.get(url)
            resp.raise_for_status()
            atomic_write(html_path, resp.content)
            time.sleep(RATE_LIMIT_SEC)

        stem = output_stem(filing)
        if chrome and html_to_pdf(chrome, html_path, out_dir / f"{stem}.pdf"):
            out_path = out_dir / f"{stem}.pdf"
        else:
            text = html_to_text(html_path.read_text(encoding="utf-8", errors="ignore"))
            if len(text) < MIN_TEXT_CHARS:
                raise ValueError("extracted text too short, filing looks empty")
            out_path = out_dir / f"{stem}.txt"
            atomic_write(out_path, text.encode())

        write_sidecar(out_path, {
            "source_url": url, "ticker": filing["ticker"], "form": filing["form"],
            "accession": filing["accession"], "period_end": filing["period_end"],
            "filing_date": filing["filing_date"], "fiscal_year": filing["year"],
            **({"fiscal_quarter": filing["quarter"]} if filing["form"] == "10-Q" else {}),
        })
        manifest.record_ok(filing["accession"], out_path.name, url, out_path.read_bytes())
        return True
    except Exception as exc:  # one bad filing must not stop the run
        logger.error("  FAILED %s: %s", output_stem(filing), exc)
        manifest.record_failed(filing["accession"], url, str(exc))
        return False


def main() -> None:
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description="Download SEC filings (HTML -> PDF/text) with resume.")
    parser.add_argument("--tickers", default=DEFAULT_TICKERS, help="Comma-separated tickers.")
    parser.add_argument("--forms", default="10-Q", help="Comma-separated form types, e.g. 10-Q,10-K.")
    parser.add_argument("--start-year", type=int, default=2025)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--kb", default=None, help="Write into data/kbs/<slug>/ (created if missing).")
    args = parser.parse_args()

    email = os.environ.get("SEC_EDGAR_CONTACT_EMAIL")
    if not email:
        sys.exit("SEC_EDGAR_CONTACT_EMAIL not set — SEC blocks requests without a contact email in the User-Agent.")

    out_dir = resolve_output_dir(args.kb, DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    chrome = _chrome_binary()
    if not chrome:
        logger.warning("no Chromium-family browser found — saving cleaned text (.txt) instead of PDF")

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
            if process_filing(session, filing, out_dir, chrome, manifest):
                ok += 1
            else:
                failed += 1
            time.sleep(RATE_LIMIT_SEC)

    logger.info("done: %d new, %d already done, %d failed -> %s", ok, skipped, failed, out_dir)
    if args.kb:
        logger.info("next: python -m backend.offline_pipeline.ingest --kb %s", args.kb)


if __name__ == "__main__":
    main()
