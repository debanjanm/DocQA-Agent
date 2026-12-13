"""Transform stage: raw downloaded files -> clean Markdown in a knowledge base folder.

Reads a raw folder (e.g. data/raw/sec), parses and cleans each .htm/.html/.pdf, and
writes <stem>.md plus <stem>.meta.json (the raw sidecar, so source links and
filing/paper metadata survive) into data/kbs/<slug>/. Raw files are never modified,
so a parser fix is just a rerun with --force. Load (etl/load/ingest.py) is the next stage.

Run:
    scripts/run_etl.sh transform --src data/raw/sec --kb sec-10q
    scripts/run_etl.sh transform --src data/raw/arxiv/<topic> --kb papers --force
"""

import argparse
import json
import logging
from pathlib import Path

from etl.common import Manifest, atomic_write, sidecar_path, write_sidecar
from etl.kb import create_kb, get_kb
from etl.logging_config import configure_logging
from etl.paths import KB_DATA_DIR
from etl.transform.parse import html_to_markdown, pdf_to_markdown, promote_sec_headings

logger = logging.getLogger(__name__)

MANIFEST_NAME = "build_manifest.json"
RAW_EXTENSIONS = {".htm", ".html", ".pdf"}


def to_markdown(raw_path: Path, meta: dict) -> str:
    """Convert one raw file (HTML or PDF) to KB Markdown; SEC filings also get part/item headings."""
    if raw_path.suffix.lower() == ".pdf":
        return pdf_to_markdown(raw_path)
    md = html_to_markdown(raw_path.read_text(encoding="utf-8", errors="ignore"))
    return promote_sec_headings(md) if meta.get("ticker") and meta.get("form") else md


def build_file(raw_path: Path, kb_dir: Path, manifest: Manifest) -> bool:
    """Convert one raw file; returns True on success. Never raises."""
    try:
        meta = json.loads(sidecar_path(raw_path).read_text()) if sidecar_path(raw_path).exists() else {}
        md = to_markdown(raw_path, meta)
        if not md.strip():
            raise ValueError("no text extracted (scanned PDF or empty page?)")
        out_path = kb_dir / f"{raw_path.stem}.md"
        data = md.encode()
        atomic_write(out_path, data)
        write_sidecar(out_path, {**meta, "raw_file": raw_path.name})
        manifest.record_ok(raw_path.name, out_path.name, meta.get("source_url", ""), data)
        return True
    except Exception as exc:  # one bad file must not stop the run
        logger.error("  FAILED %s: %s", raw_path.name, exc)
        manifest.record_failed(raw_path.name, "", str(exc))
        return False


def build_kb(src: Path, slug: str, *, force: bool = False) -> dict:
    """Transform every raw file in `src` into data/kbs/<slug>/; returns counts."""
    try:
        get_kb(slug)
    except KeyError:
        create_kb(slug.replace("-", " ").title(), slug=slug)
    kb_dir = KB_DATA_DIR / slug
    manifest = Manifest(kb_dir, MANIFEST_NAME)

    built = skipped = failed = 0
    for raw_path in sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS):
        if not force and manifest.is_done(raw_path.name):
            skipped += 1
            continue
        logger.info("  %s", raw_path.name)
        if build_file(raw_path, kb_dir, manifest):
            built += 1
        else:
            failed += 1
    logger.info("done: %d built, %d already built, %d failed -> %s", built, skipped, failed, kb_dir)
    return {"built": built, "skipped": skipped, "failed": failed}


def main() -> None:
    """CLI entry point."""
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description="Parse raw files into clean Markdown inside a knowledge base.")
    parser.add_argument("--src", required=True, help="Raw folder, e.g. data/raw/sec or data/raw/arxiv/<topic>.")
    parser.add_argument("--kb", required=True, help="Target KB slug (created if missing).")
    parser.add_argument("--force", action="store_true", help="Rebuild files already built.")
    args = parser.parse_args()
    src = Path(args.src)
    if not src.is_dir():
        raise SystemExit(f"Source folder not found: {src}")
    build_kb(src, args.kb, force=args.force)
    logger.info("next: scripts/run_etl.sh load --kb %s", args.kb)


if __name__ == "__main__":
    main()
