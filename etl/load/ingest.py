"""Load stage: data/kbs/<slug>/* -> FAISS + BM25 search indexes, incrementally.

Markdown is split by heading and page so each chunk knows its section (and page, for
PDF-derived text); other file types use plain size-based chunks. Only re-embeds files
whose content hash changed since the last run; removed files have their chunks deleted
from the index. State lives in faiss_indexes/<slug>/manifest.json next to the index.

Run:
    scripts/run_etl.sh load                  # all KBs, incremental
    scripts/run_etl.sh load --kb hr-policies # just this KB
    scripts/run_etl.sh load --rebuild        # wipe + full re-embed
"""

import argparse
import hashlib
import json
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from etl.common import sidecar_path
from etl.embeddings import get_embeddings
from etl.index_store import load_index_or_none, save_bm25, save_index
from etl.kb import KnowledgeBase, list_knowledge_bases
from etl.load.loaders import SUPPORTED_EXTENSIONS, load_source_file
from etl.logging_config import configure_logging
from etl.paths import INDEX_DIR, KB_DATA_DIR
from etl.transform.parse import PAGE_MARKER_RE

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

MANIFEST_NAME = "manifest.json"
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_MD_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS, strip_headers=False)
_MAX_SECTION_CHARS = 120

# Filings named "<YYYY> Q<N> <TICKER>" (the SEC extractor's convention) get
# structured fiscal_year/fiscal_quarter metadata so retrieval can filter to
# an exact period when the query names one — purely pattern-driven, not
# gated on kb_slug, so any KB with this naming benefits and others are
# untouched.
_PERIOD_RE = re.compile(r"^(\d{4})\s+Q([1-4])\b", re.IGNORECASE)

# Chunk metadata a document's <doc>.meta.json sidecar must not override.
_RESERVED_METADATA = {"source", "kb_slug", "chunk_index", "doc_title", "page", "section"}


# ── Files and manifest ───────────────────────────────────────────────────────


def _load_sidecar(path: Path) -> dict:
    meta_path = sidecar_path(path)
    if not meta_path.exists():
        return {}
    return {k: v for k, v in json.loads(meta_path.read_text()).items() if k not in _RESERVED_METADATA}


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _discover_source_files(kb_dir: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(kb_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files[str(path.relative_to(kb_dir))] = path
    return files


def _load_manifest(index_dir: Path) -> dict:
    manifest_path = index_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {"files": {}}
    return json.loads(manifest_path.read_text())


def _save_manifest(index_dir: Path, manifest: dict) -> None:
    (index_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))


# ── Splitting ────────────────────────────────────────────────────────────────


def _split_markdown(text: str) -> list[Document]:
    """Split Markdown into chunks that know their section and page.

    Section is the heading path ("Item 2 > MD&A"); page comes from the `<!-- page N -->`
    markers the transform writes for PDF-derived text.
    """
    parts = PAGE_MARKER_RE.split(text)  # [before first marker, n1, text1, n2, text2, ...]
    segments = [(None, parts[0])] + [(int(parts[i]) - 1, parts[i + 1]) for i in range(1, len(parts), 2)]
    pieces = [(page, doc) for page, body in segments if body.strip() for doc in _MD_SPLITTER.split_text(body)]
    # A single H1 is the document's title (arXiv papers), not a section: repeating it in
    # every path would crowd out the real section name. Several H1s (SEC "PART I/II") stay.
    titles = {doc.metadata["h1"] for _, doc in pieces if "h1" in doc.metadata}
    keys = [key for _, key in _HEADERS if not (key == "h1" and len(titles) == 1)]
    docs: list[Document] = []
    for page, doc in pieces:
        section = " > ".join(doc.metadata[key] for key in keys if key in doc.metadata)
        doc.metadata = {
            **({"page": page} if page is not None else {}),
            **({"section": section[:_MAX_SECTION_CHARS]} if section else {}),
        }
        docs.append(doc)
    return SPLITTER.split_documents(docs)


def _split_file(kb: KnowledgeBase, relpath: str, path: Path) -> tuple[list[Document], list[str]]:
    docs = load_source_file(path)
    chunks = (
        _split_markdown("\n".join(d.page_content for d in docs))
        if path.suffix.lower() == ".md"
        else SPLITTER.split_documents(docs)
    )
    ids = [uuid.uuid4().hex for _ in chunks]
    period_match = _PERIOD_RE.match(path.stem)
    sidecar = _load_sidecar(path)
    for i, (chunk, _chunk_id) in enumerate(zip(chunks, ids, strict=True)):
        chunk.metadata.update(
            {
                "source": relpath,
                "kb_slug": kb.slug,
                "chunk_index": i,
                "doc_title": path.stem,
            }
        )
        if period_match:
            chunk.metadata["fiscal_year"] = int(period_match.group(1))
            chunk.metadata["fiscal_quarter"] = int(period_match.group(2))
        chunk.metadata.update(sidecar)
        # Prefix the embedded text with the document title so a chunk's own
        # embedding carries its document identity (e.g. "2026 Q1 AAPL") even
        # when the chunk's prose never restates it — otherwise exact-document
        # queries ("Apple Q1 2026 revenue") can lose to chunks that happen to
        # discuss the topic more verbosely but belong to the wrong filing.
        section = chunk.metadata.get("section")
        chunk.page_content = f"[{path.stem}{' | ' + section if section else ''}]\n{chunk.page_content}"
    return chunks, ids


# ── Incremental indexing ─────────────────────────────────────────────────────


def _drop_removed_files(manifest: dict, current_hashes: dict[str, str], index: Any) -> int:
    """Delete chunks of files that no longer exist and drop them from the manifest."""
    removed = 0
    for relpath in list(manifest["files"]):
        if relpath not in current_hashes:
            chunk_ids = manifest["files"][relpath]["chunk_ids"]
            if index is not None and chunk_ids:
                index.delete(chunk_ids)
            del manifest["files"][relpath]
            removed += 1
    return removed


def _embed_new_and_changed(
    kb: KnowledgeBase,
    manifest: dict,
    current_files: dict[str, Path],
    current_hashes: dict[str, str],
    index: Any,
) -> tuple[Any, dict[str, int]]:
    """Re-embed new or changed files. Returns the (possibly created) index and counts."""
    counts = {"new": 0, "changed": 0, "unchanged": 0}
    for relpath, path in current_files.items():
        prior = manifest["files"].get(relpath)
        status = _file_status(prior, current_hashes[relpath])
        counts[status] += 1
        if status == "unchanged":
            continue
        if status == "changed" and index is not None and prior["chunk_ids"]:
            index.delete(prior["chunk_ids"])

        chunks, ids = _split_file(kb, relpath, path)
        if chunks:
            index = _add_chunks(index, chunks, ids)
        manifest["files"][relpath] = {"hash": current_hashes[relpath], "chunk_ids": ids if chunks else []}
    return index, counts


def _file_status(prior: dict | None, current_hash: str) -> str:
    """Classify a source file against its manifest entry: new, changed or unchanged."""
    if prior is None:
        return "new"
    return "unchanged" if prior["hash"] == current_hash else "changed"


def _add_chunks(index: Any, chunks: list[Document], ids: list[str]) -> Any:
    """Add chunks to the index, creating it on the first batch; returns the index."""
    if index is None:
        return FAISS.from_documents(chunks, get_embeddings(), ids=ids)
    index.add_documents(chunks, ids=ids)
    return index


def _save_indexes(kb: KnowledgeBase, index_dir: Path, index: Any, manifest: dict) -> None:
    save_index(kb.slug, index)
    # BM25 has no incremental add/delete API, so it's always rebuilt in full
    # from the FAISS docstore (cheap: pure term-frequency stats, no embedding
    # calls) — this also means a plain (non --rebuild) ingest run backfills
    # bm25.pkl for any KB that predates hybrid search.
    all_docs = list(index.docstore._dict.values())
    all_ids = list(index.docstore._dict.keys())
    save_bm25(kb.slug, all_docs, all_ids)
    _save_manifest(index_dir, manifest)


def ingest_kb(kb: KnowledgeBase, *, rebuild: bool = False) -> dict:
    """Index a KB's source files into FAISS + BM25, re-embedding only what changed.

    Args:
        kb: KB to index.
        rebuild: Wipe the existing index and re-embed everything.

    Returns:
        Counts of new, changed, removed and unchanged files, and the total chunk count.
    """
    kb_dir = KB_DATA_DIR / kb.slug
    index_dir = INDEX_DIR / kb.slug

    if rebuild and index_dir.exists():
        shutil.rmtree(index_dir)

    manifest = {"files": {}} if rebuild else _load_manifest(index_dir)
    # An index with no manifest entries is orphaned (e.g. built by a prior
    # non-incremental ingest run) — its vectors aren't accounted for, so
    # reusing it would silently accumulate untracked duplicates. Treat it
    # as absent and rebuild fresh instead.
    index: Any = None if (rebuild or not manifest["files"]) else load_index_or_none(kb.slug)

    current_files = _discover_source_files(kb_dir)
    current_hashes = {relpath: _hash_file(path) for relpath, path in current_files.items()}

    removed_count = _drop_removed_files(manifest, current_hashes, index)
    index, counts = _embed_new_and_changed(kb, manifest, current_files, current_hashes, index)

    total_chunks = sum(len(f["chunk_ids"]) for f in manifest["files"].values())
    summary = {
        "new": counts["new"],
        "changed": counts["changed"],
        "removed": removed_count,
        "unchanged": counts["unchanged"],
        "total_chunks": total_chunks,
    }

    if total_chunks == 0:
        if index_dir.exists():
            shutil.rmtree(index_dir)
        logger.warning("[%s] no ingestible content, skipped (removed stale index if any)", kb.slug)
        return summary

    _save_indexes(kb, index_dir, index, manifest)
    logger.info(
        "[%s] new=%d changed=%d removed=%d unchanged=%d -> %d chunks",
        kb.slug,
        counts["new"],
        counts["changed"],
        removed_count,
        counts["unchanged"],
        total_chunks,
    )
    return summary


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    configure_logging(plain=True)
    parser = argparse.ArgumentParser(description="Ingest KB source files into FAISS indexes.")
    parser.add_argument("--kb", action="append", dest="slugs", help="Limit to this KB slug (repeatable).")
    parser.add_argument("--rebuild", action="store_true", help="Wipe and fully re-embed the selected KB(s).")
    args = parser.parse_args()

    kbs = list_knowledge_bases()
    if args.slugs:
        kbs = [kb for kb in kbs if kb.slug in args.slugs]
        missing = set(args.slugs) - {kb.slug for kb in kbs}
        if missing:
            raise SystemExit(f"Unknown KB slug(s): {', '.join(sorted(missing))}")

    for kb in kbs:
        ingest_kb(kb, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
