"""Cross-encoder reranking: re-score a candidate pool against the query, keep the best.

A bi-encoder (FAISS) and BM25 each score query and passage separately; a cross-encoder reads
them together, which is slower but sharper, so it only re-scores the fused top candidates.
The model runs locally (sentence-transformers), like the embeddings: no API key.
"""

import logging
import threading
from typing import Any

from langchain_core.documents import Document

from ai.config import get_settings

logger = logging.getLogger(__name__)

# ── Model cache ──────────────────────────────────────────────────────────────

_models: dict[str, Any] = {}
_lock = threading.Lock()


def get_reranker(model_name: str) -> Any:
    """Load (once) and return a sentence-transformers CrossEncoder."""
    with _lock:
        if model_name not in _models:
            from sentence_transformers import CrossEncoder  # heavy import, only when reranking

            logger.info("loading reranker model=%s", model_name)
            _models[model_name] = CrossEncoder(model_name)
        return _models[model_name]


# ── Rerank ───────────────────────────────────────────────────────────────────


def rerank_docs(query: str, docs: list[Document], k: int, model_name: str | None = None) -> list[Document]:
    """Return the `k` passages the cross-encoder scores highest for `query`, best first."""
    if not docs:
        return []
    model = get_reranker(model_name or get_settings().reranker_model)
    scores = model.predict([(query, d.page_content) for d in docs])
    order = sorted(range(len(docs)), key=lambda i: float(scores[i]), reverse=True)
    return [docs[i] for i in order[:k]]
