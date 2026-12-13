"""ChromaDB vector store for memories.

Ported from AIF-Remembrane's clients/chroma_client.py, with one real change:
embeddings come from etl.embeddings.get_embeddings() (local
sentence-transformers, 384-dim, free) instead of the OpenRouter embedding
API — same model every other KB/eval in Shonku already uses.
"""

import logging
import os
from pathlib import Path

import chromadb
from chromadb import Collection
from chromadb.api.types import Documents, Embeddings, Where
from chromadb.utils.embedding_functions import EmbeddingFunction

from ai.memory.models import Memory, MemoryMetadata, MemoryScope, ScoredMemory

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent


class _NoOpEmbeddingFunction(EmbeddingFunction):
    """Placeholder embedding function that must never run.

    We always pass pre-computed embeddings directly; this only stops ChromaDB from
    registering its own default (different dim) model.
    """

    def __call__(self, input: Documents) -> Embeddings:
        raise RuntimeError("_NoOpEmbeddingFunction should never be invoked directly.")


def _build_where(scope: MemoryScope) -> Where | None:
    return scope.to_filter()


def _doc_to_memory(id: str, document: str, metadata: dict, embedding: list[float] | None = None) -> Memory:
    scope = MemoryScope(
        user_id=metadata.get("user_id", ""),
        agent_id=metadata.get("agent_id") or None,
        run_id=metadata.get("run_id") or None,
    )
    meta = MemoryMetadata(
        scope=scope,
        confidence=float(metadata.get("confidence", 1.0)),
    )
    return Memory(id=id, content=document, metadata=meta, embedding=embedding)


class ChromaMemoryStore:
    """Vector store for memories on a persistent local ChromaDB collection."""

    def __init__(self) -> None:
        persist_path = os.environ.get("CHROMA_PERSIST_PATH", "./data/chroma")
        path = Path(persist_path)
        if not path.is_absolute():
            path = ROOT / persist_path
        path.mkdir(parents=True, exist_ok=True)
        self._collection_name = os.environ.get("CHROMA_COLLECTION", "memories")
        self._chroma = chromadb.PersistentClient(path=str(path))
        self._collection: Collection = self._chroma.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=_NoOpEmbeddingFunction(),
        )
        logger.info("chroma memory collection ready collection=%s path=%s", self._collection_name, path)

    def upsert(self, memories: list[Memory]) -> list[str]:
        """Insert or replace memories; returns their ids."""
        if not memories:
            return []
        ids = [m.id for m in memories]
        documents = [m.content for m in memories]
        metadatas = [m.metadata.to_dict() for m in memories]
        embeddings = [m.embedding for m in memories if m.embedding is not None]
        kwargs: dict = {"ids": ids, "documents": documents, "metadatas": metadatas}
        if len(embeddings) == len(memories):
            kwargs["embeddings"] = embeddings
        self._collection.upsert(**kwargs)
        return ids

    def search(self, query_embedding: list[float], scope: MemoryScope, top_k: int = 10) -> list[ScoredMemory]:
        """Return the memories closest to `query_embedding` within `scope`, best first."""
        where = _build_where(scope)
        if self._collection.count() == 0:
            return []
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],  # type: ignore[arg-type]
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            err = str(e)
            if "greater than number of elements" in err or "Number of requested results" in err:
                try:
                    results = self._collection.query(
                        query_embeddings=[query_embedding],  # type: ignore[arg-type]
                        n_results=1,
                        where=where,
                        include=["documents", "metadatas", "distances"],
                    )
                except Exception:
                    return []
            else:
                raise

        scored: list[ScoredMemory] = []
        ids = results["ids"][0]
        docs = (results["documents"] or [[]])[0]
        metas = (results["metadatas"] or [[]])[0]
        distances = (results["distances"] or [[]])[0]
        for mid, doc, meta, dist in zip(ids, docs, metas, distances, strict=True):
            similarity = 1.0 - (dist / 2.0)  # cosine distance 0-2 -> similarity 0-1
            scored.append(ScoredMemory(memory=_doc_to_memory(mid, doc, dict(meta)), score=similarity))
        return sorted(scored, key=lambda x: x.score, reverse=True)
