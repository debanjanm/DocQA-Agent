"""On-disk search indexes (FAISS + BM25) per KB.

A contract: Load writes them here, the backend's search reads them, so the location, file format and BM25
tokenizer live in one place.
"""

import logging
import pickle  # nosec B403
import re

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from etl.embeddings import get_embeddings
from etl.paths import INDEX_DIR

logger = logging.getLogger(__name__)

BM25_FILENAME = "bm25.pkl"

# Without stopword removal, BM25's raw term-frequency scoring lets a short
# chunk that happens to repeat common words ("what", "was", "in") plus one
# or two real query terms outscore a longer, genuinely relevant chunk — this
# is standard IR practice, not optional polish (confirmed empirically: an
# unrelated company's filing was outranking the correct one before this).
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "and",
        "or",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "by",
        "from",
        "what",
        "which",
        "who",
        "whom",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, the BM25 tokenizer for both write and read."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOPWORDS]


def save_index(kb_slug: str, index: FAISS) -> None:
    """Write a KB's FAISS index to disk."""
    out_dir = INDEX_DIR / kb_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(out_dir))


def save_bm25(kb_slug: str, docs: list[Document], ids: list[str]) -> None:
    """Build and write a KB's BM25 index over `docs`."""
    out_dir = INDEX_DIR / kb_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    bm25 = BM25Okapi([tokenize(doc.page_content) for doc in docs])
    with open(out_dir / BM25_FILENAME, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": docs, "ids": ids}, f)
    logger.info("saved bm25 index kb_slug=%s docs=%d", kb_slug, len(docs))


def load_index_or_none(kb_slug: str) -> FAISS | None:
    """Load a KB's FAISS index, or None if it hasn't been built."""
    idx_dir = INDEX_DIR / kb_slug
    if not idx_dir.exists():
        return None
    index = FAISS.load_local(str(idx_dir), get_embeddings(), allow_dangerous_deserialization=True)
    logger.debug("loaded index kb_slug=%s vectors=%d", kb_slug, index.index.ntotal)
    return index


def read_bm25_or_none(kb_slug: str) -> dict | None:
    """Load a KB's BM25 index, or None if it hasn't been built."""
    path = INDEX_DIR / kb_slug / BM25_FILENAME
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)  # noqa: S301  # nosec B301
