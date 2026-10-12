"""The embedding model. A contract: Load embeds chunks with it and search embeds queries with
it, so both sides must use this one function (backend memory uses it too)."""

import logging
import time

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info("loading embedding model %s", EMBEDDING_MODEL)
        start = time.monotonic()
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        logger.info("embedding model loaded in %.2fs", time.monotonic() - start)
    return _embeddings
