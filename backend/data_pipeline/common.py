"""Plumbing shared by the per-source download pipelines (SEC, arXiv): a retrying
HTTP session, atomic writes, a resume ledger, metadata sidecars, and an HTML
text extractor. Each pipeline stays its own script — this is only the part
they'd otherwise copy.
"""

import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

MANIFEST_NAME = "download_manifest.json"
MIN_PDF_BYTES = 1000


class _TimeoutSession(requests.Session):
    def __init__(self, timeout: float):
        super().__init__()
        self._timeout = timeout

    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return super().request(*args, **kwargs)


def make_session(user_agent: str, retries: int = 5, timeout: float = 30) -> requests.Session:
    """Session that retries 429/5xx with exponential backoff (honoring
    Retry-After) and never hangs without a timeout."""
    session = _TimeoutSession(timeout)
    session.headers["User-Agent"] = user_agent
    retry = Retry(
        total=retries, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",), respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def atomic_write(path: Path, data: bytes) -> None:
    """Write via temp file + rename so a crash never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def looks_like_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-" and len(data) >= MIN_PDF_BYTES


def write_sidecar(doc_path: Path, meta: dict) -> None:
    """<doc>.meta.json beside the document — ingest merges it into chunk metadata."""
    atomic_write(sidecar_path(doc_path), json.dumps(meta, indent=2).encode())


def sidecar_path(doc_path: Path) -> Path:
    return doc_path.with_suffix(".meta.json")


class Manifest:
    """Per-output-dir ledger of what was fetched, so reruns resume and failures are reportable."""

    def __init__(self, directory: Path):
        self._path = directory / MANIFEST_NAME
        self._data: dict[str, dict] = json.loads(self._path.read_text()) if self._path.exists() else {}

    def is_done(self, doc_id: str) -> bool:
        entry = self._data.get(doc_id)
        return bool(entry and entry["status"] == "ok" and (self._path.parent / entry["file"]).exists())

    def record_ok(self, doc_id: str, file: str, url: str, data: bytes) -> None:
        self._set(doc_id, {"status": "ok", "file": file, "url": url, "sha256": sha256_bytes(data)})

    def record_failed(self, doc_id: str, url: str, error: str) -> None:
        self._set(doc_id, {"status": "failed", "url": url, "error": error})

    def failures(self) -> dict[str, dict]:
        return {k: v for k, v in self._data.items() if v["status"] == "failed"}

    def _set(self, doc_id: str, entry: dict) -> None:
        entry["at"] = datetime.now(timezone.utc).isoformat()
        self._data[doc_id] = entry
        atomic_write(self._path, json.dumps(self._data, indent=2).encode())


class _TextExtractor(HTMLParser):
    """Strips tags to plain text, dropping script/style and inline-XBRL header content."""

    _SKIP = ("script", "style", "ix:header")

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            text = data.strip()
            if text:
                self._parts.append(text)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser._parts)


def resolve_output_dir(kb_slug: str | None, default: Path) -> Path:
    """--kb <slug> writes straight into that KB's folder (created if missing);
    otherwise the scratch dir. Ingestion is still a separate, explicit step."""
    if not kb_slug:
        return default
    from backend.knowledge.kb import KB_DATA_DIR, create_kb, get_kb

    try:
        get_kb(kb_slug)
    except KeyError:
        create_kb(kb_slug.replace("-", " ").title(), slug=kb_slug)
    return KB_DATA_DIR / kb_slug
