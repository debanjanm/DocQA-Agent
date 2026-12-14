"""arXiv extractor.

Topic search -> full-text HTML (arxiv.org, then ar5iv), falling back to the paper's PDF. Fetch and store only,
into data/raw/arxiv/<topic>/; the transform stage (etl/transform/build_kb.py) turns the files into clean
Markdown.

Robustness: retrying session for every fetch (including the PDF — the arxiv
library's own download has no retry and can leave a partial file), atomic
writes, output validation, a download_manifest.json ledger so reruns resume,
and a <name>.meta.json sidecar (abs-page URL, authors, ...) that the transform
stage carries into chunk metadata so answers can link back to the paper.

Run:
    scripts/run_etl.sh extract arxiv --topic "diffusion models" --count 10
"""

import argparse
import logging
import re
from pathlib import Path

import arxiv
import requests

from etl.common import Manifest, atomic_write, looks_like_pdf, make_session, write_sidecar
from etl.logging_config import configure_logging
from etl.paths import RAW_DIR

logger = logging.getLogger(__name__)

OUTPUT_DIR = RAW_DIR / "arxiv"
MIN_HTML_CHARS = 20_000  # shorter than this is an abstract/stub page, not a paper

FULL_TEXT_MARKERS = (
    "<article",
    'class="ltx_paper"',
    'class="ltx_content"',
    'id="main-content"',
    '<section class="ltx_section"',
)
ABSTRACT_ONLY_MARKERS = ('<div id="abs">', 'class="abstract mathjax"', "no html for", "not yet available")


def _clean_filename(title: str) -> str:
    return re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")


def _is_full_text_html(html: str) -> bool:
    lower = html.lower()
    if any(marker in lower for marker in ABSTRACT_ONLY_MARKERS):
        return False
    return any(marker in lower for marker in FULL_TEXT_MARKERS)


def _fetch_html(session: requests.Session, url: str) -> bytes | None:
    try:
        resp = session.get(url)
    except Exception as exc:
        logger.warning("  HTML fetch failed for %s: %s", url, exc)
        return None
    if resp.status_code == 200 and len(resp.text) >= MIN_HTML_CHARS and _is_full_text_html(resp.text):
        return resp.content
    return None


def _fetch_pdf(session: requests.Session, url: str) -> bytes:
    resp = session.get(url)
    resp.raise_for_status()
    if not looks_like_pdf(resp.content):
        raise ValueError("response is not a valid PDF")
    return resp.content


def download_topic(topic: str, count: int, out_dir: Path) -> None:
    """Search arXiv for `topic` and download up to `count` papers into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session = make_session("DocQA-Agent research tool (arxiv downloader)")
    manifest = Manifest(out_dir)

    logger.info("searching arXiv for %r (%d papers)...", topic, count)
    search = arxiv.Search(query=topic, max_results=count, sort_by=arxiv.SortCriterion.Relevance)
    results = list(arxiv.Client().results(search))

    ok = skipped = failed = 0
    for i, result in enumerate(results, 1):
        paper_id = result.get_short_id().split("v")[0]
        if manifest.is_done(paper_id):
            skipped += 1
            continue
        stem = f"{paper_id}_{_clean_filename(result.title)}"
        logger.info("[%d/%d] %s (%s)", i, len(results), result.title, paper_id)
        try:
            html = _fetch_html(session, f"https://arxiv.org/html/{paper_id}") or _fetch_html(
                session, f"https://ar5iv.labs.arxiv.org/html/{paper_id}"
            )
            if html is not None:
                out_path, data = out_dir / f"{stem}.html", html
            else:
                out_path, data = out_dir / f"{stem}.pdf", _fetch_pdf(session, result.pdf_url)
            atomic_write(out_path, data)
            write_sidecar(
                out_path,
                {
                    "source_url": result.entry_id,
                    "arxiv_id": paper_id,
                    "title": result.title,
                    "authors": [a.name for a in result.authors],
                    "published": result.published.date().isoformat(),
                },
            )
            manifest.record_ok(paper_id, out_path.name, result.entry_id, data)
            logger.info("  saved (%s)", out_path.suffix[1:])
            ok += 1
        except Exception as exc:  # one bad paper must not stop the run
            logger.error("  FAILED: %s", exc)
            manifest.record_failed(paper_id, result.entry_id, str(exc))
            failed += 1

    logger.info("done: %d saved, %d already done, %d failed -> %s", ok, skipped, failed, out_dir)


def main() -> None:
    """CLI entry point."""
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(
        description="Download arXiv papers by topic (HTML-first, PDF fallback, resumable)."
    )
    parser.add_argument("--topic", required=True, help="Search topic/query.")
    parser.add_argument("--count", type=int, default=10, help="Number of papers to fetch.")
    args = parser.parse_args()
    out_dir = OUTPUT_DIR / _clean_filename(args.topic)
    download_topic(args.topic, args.count, out_dir)
    logger.info("next: scripts/run_etl.sh transform --src %s --kb <slug>", out_dir)


if __name__ == "__main__":
    main()
