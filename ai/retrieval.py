"""Query-time hybrid (BM25 + FAISS) search over the per-KB indexes the ETL's Load stage builds.

Embeddings run locally (sentence-transformers) so retrieval needs no API key. Index
location/format, the embedding model and the BM25 tokenizer come from `etl` so that the
writer and the reader can never disagree.
"""

import logging
import re
import threading
import time

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from etl.index_store import load_index_or_none, read_bm25_or_none, tokenize

logger = logging.getLogger(__name__)

# ── Config and caches ────────────────────────────────────────────────────────

RRF_K = 60  # standard Reciprocal Rank Fusion constant

_loaded_indexes: dict[str, FAISS] = {}
_loaded_bm25: dict[str, dict | None] = {}
_load_lock = threading.Lock()  # parallel tool calls hit a cold cache together; load each index once


# ── Fiscal-period filter ─────────────────────────────────────────────────────

# Adjacent-quarter fix: dense embeddings can't reliably tell apart two
# filings from the same company whose boilerplate barely changes quarter to
# quarter. When the query names both a year and a quarter explicitly, narrow
# candidates to that exact period before ranking — conservative on purpose:
# a year or quarter named alone isn't a strong enough signal to safely
# exclude candidates, so it falls through to today's unfiltered behavior.
_YEAR_RE = re.compile(r"\b(\d{4})\b")
_QUARTER_RE = re.compile(r"\bQ([1-4])\b", re.IGNORECASE)


def _parse_query_period(query: str) -> tuple[int, int] | None:
    year_match = _YEAR_RE.search(query)
    quarter_match = _QUARTER_RE.search(query)
    if not year_match or not quarter_match:
        return None
    return int(year_match.group(1)), int(quarter_match.group(1))


def _filter_by_period(docs: list[Document], year: int, quarter: int) -> list[Document]:
    """Keep docs from the asked-for quarter.

    A doc stays if it has no fiscal_year metadata at all (never excludes non-quarterly KBs)
    or its fiscal_year/fiscal_quarter match exactly.
    """
    return [
        d
        for d in docs
        if d.metadata.get("fiscal_year") is None
        or (d.metadata.get("fiscal_year") == year and d.metadata.get("fiscal_quarter") == quarter)
    ]


# ── Index loading ────────────────────────────────────────────────────────────


def load_bm25_or_none(kb_slug: str) -> dict | None:
    """Load (and cache) a KB's BM25 index, or None if it has none."""
    with _load_lock:
        if kb_slug not in _loaded_bm25:
            _loaded_bm25[kb_slug] = read_bm25_or_none(kb_slug)
            logger.debug("loaded bm25 index kb_slug=%s present=%s", kb_slug, _loaded_bm25[kb_slug] is not None)
        return _loaded_bm25[kb_slug]


def load_index(kb_slug: str) -> FAISS:
    """Load (and cache) a KB's FAISS index.

    Raises:
        FileNotFoundError: The KB has not been loaded by the ETL yet.
    """
    with _load_lock:
        if kb_slug not in _loaded_indexes:
            index = load_index_or_none(kb_slug)
            if index is None:
                logger.error("no FAISS index for kb_slug=%s", kb_slug)
                raise FileNotFoundError(
                    f"No FAISS index for KB '{kb_slug}'. Run `scripts/run_etl.sh load --kb {kb_slug}` first."
                )
            _loaded_indexes[kb_slug] = index
        return _loaded_indexes[kb_slug]


# ── Hybrid search ────────────────────────────────────────────────────────────


def _rrf_merge(ranked_lists: list[list[Document]], k: int) -> list[Document]:
    """Merge ranked result lists with Reciprocal Rank Fusion.

    Combines several ranked result lists by rank position only (1/(rank+RRF_K) per list), not raw score —
    avoids having to normalize incomparable scales (FAISS distance vs. BM25 score).
    """
    scores: dict[str, float] = {}
    doc_by_key: dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = f"{doc.metadata.get('source')}:{doc.metadata.get('chunk_index')}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + RRF_K)
            doc_by_key.setdefault(key, doc)
    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [doc_by_key[key] for key in ranked_keys[:k]]


def search(kb_slug: str, query: str, k: int = 6) -> list[Document]:
    """Hybrid FAISS + BM25 search over one KB.

    If the query names a fiscal quarter, results are filtered to that filing. Dense and keyword
    rankings are merged with Reciprocal Rank Fusion.

    Args:
        kb_slug: KB to search.
        query: User or agent query.
        k: Number of passages to return.

    Returns:
        Up to `k` passages, best first.
    """
    logger.info("search kb_slug=%s k=%d query=%r", kb_slug, k, query)
    start = time.monotonic()
    index = load_index(kb_slug)
    bundle = load_bm25_or_none(kb_slug)
    period = _parse_query_period(query)

    if bundle is None:
        # Not yet re-ingested since hybrid search was added — fall back to
        # plain dense search rather than erroring.
        fetch_k = k * 3 if period else k
        results = index.similarity_search(query, k=fetch_k)
        if period:
            results = _filter_by_period(results, *period)[:k]
        logger.info(
            "search kb_slug=%s (dense-only, no bm25 index) returned %d results in %.3fs",
            kb_slug,
            len(results),
            time.monotonic() - start,
        )
        return results

    # Over-fetch a wider pool when a period was named so narrowing to that
    # exact quarter doesn't starve the final top-k.
    fetch_k = max(k * 2, 12) * (3 if period else 1)
    dense_results = index.similarity_search(query, k=fetch_k)

    query_tokens = tokenize(query)
    bm25_scores = bundle["bm25"].get_scores(query_tokens)
    sparse_order = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:fetch_k]
    sparse_results = [bundle["docs"][i] for i in sparse_order]

    if period:
        dense_results = _filter_by_period(dense_results, *period)
        sparse_results = _filter_by_period(sparse_results, *period)

    results = _rrf_merge([dense_results, sparse_results], k=k)
    logger.info(
        "search kb_slug=%s (hybrid) returned %d results in %.3fs",
        kb_slug,
        len(results),
        time.monotonic() - start,
    )
    return results
