"""Plumbing shared by the ETL stages (SEC and arXiv extractors, the KB transform).

A retrying HTTP session, atomic writes, a resume ledger and metadata sidecars. Each stage stays its own script
— this is only the part they'd otherwise copy.
"""

import hashlib
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MANIFEST_NAME = "download_manifest.json"
MIN_PDF_BYTES = 1000


# ── HTTP ─────────────────────────────────────────────────────────────────────


class _TimeoutSession(requests.Session):
    def __init__(self, timeout: float) -> None:
        super().__init__()
        self._timeout = timeout

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:  # type: ignore[override]
        kwargs.setdefault("timeout", self._timeout)
        return super().request(*args, **kwargs)


def make_session(user_agent: str, retries: int = 5, timeout: float = 30) -> requests.Session:
    """Build an HTTP session that retries and always times out.

    Retries 429/5xx with exponential backoff (honoring Retry-After) and never hangs
    without a timeout.
    """
    session = _TimeoutSession(timeout)
    session.headers["User-Agent"] = user_agent
    retry = Retry(
        total=retries,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# ── Files and hashing ────────────────────────────────────────────────────────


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
    """Hex SHA-256 of `data`."""
    return hashlib.sha256(data).hexdigest()


def looks_like_pdf(data: bytes) -> bool:
    """True if `data` starts with the PDF magic bytes."""
    return data[:5] == b"%PDF-" and len(data) >= MIN_PDF_BYTES


# ── Sidecars ─────────────────────────────────────────────────────────────────


def write_sidecar(doc_path: Path, meta: dict) -> None:
    """<doc>.meta.json beside the document — ingest merges it into chunk metadata."""
    atomic_write(sidecar_path(doc_path), json.dumps(meta, indent=2).encode())


def sidecar_path(doc_path: Path) -> Path:
    """Path of the `.meta.json` sidecar that sits next to a document."""
    return doc_path.with_suffix(".meta.json")


# ── Resume ledger ────────────────────────────────────────────────────────────


class Manifest:
    """Per-output-dir ledger of what was fetched, so reruns resume and failures are reportable."""

    def __init__(self, directory: Path, name: str = MANIFEST_NAME) -> None:
        self._path = directory / name
        self._data: dict[str, dict] = json.loads(self._path.read_text()) if self._path.exists() else {}

    def is_done(self, doc_id: str) -> bool:
        """True if `doc_id` was fetched OK and its file still exists."""
        entry = self._data.get(doc_id)
        return bool(entry and entry["status"] == "ok" and (self._path.parent / entry["file"]).exists())

    def record_ok(self, doc_id: str, file: str, url: str, data: bytes) -> None:
        """Record a successful fetch with its file, URL and content hash."""
        self._set(doc_id, {"status": "ok", "file": file, "url": url, "sha256": sha256_bytes(data)})

    def record_failed(self, doc_id: str, url: str, error: str) -> None:
        """Record a failed fetch with its error."""
        self._set(doc_id, {"status": "failed", "url": url, "error": error})

    def failures(self) -> dict[str, dict]:
        """All failed entries, keyed by doc id."""
        return {k: v for k, v in self._data.items() if v["status"] == "failed"}

    def _set(self, doc_id: str, entry: dict) -> None:
        entry["at"] = datetime.now(UTC).isoformat()
        self._data[doc_id] = entry
        atomic_write(self._path, json.dumps(self._data, indent=2).encode())
