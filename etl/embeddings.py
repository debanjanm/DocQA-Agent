"""The embedding model.

A contract: Load embeds chunks with it and search embeds queries with it, so both sides must use this one
function (backend memory uses it too).
"""

import logging
import threading
import time

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_lock = threading.Lock()  # guards loading the model
_encode_lock = (
    threading.Lock()
)  # the agent runs parallel tool calls; two threads encoding at once segfault (torch on MPS)


class _SerializedEmbeddings(HuggingFaceEmbeddings):
    """One encode at a time. Queries are short, so the wait is small."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with _encode_lock:
            return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        with _encode_lock:
            return super().embed_query(text)


_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the shared embedding model, loading it on first use (thread-safe)."""
    global _embeddings
    with _lock:
        if _embeddings is None:
            logger.info("loading embedding model %s", EMBEDDING_MODEL)
            start = time.monotonic()
            _embeddings = _SerializedEmbeddings(model_name=EMBEDDING_MODEL)  # type: ignore[call-arg]
            logger.info("embedding model loaded in %.2fs", time.monotonic() - start)
        return _embeddings
