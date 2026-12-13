"""MemoryManager — Extract -> Store on ChromaDB (vectors).

Minimal on purpose: one LLM call per turn (fact extraction); a new fact that is near-identical to an existing
memory replaces it (newest wins, which also handles "actually my name is X" corrections) instead of a second
LLM call deciding ADD/UPDATE/DELETE. Sync port of AIF-Remembrane's memory/manager.py, vector half only.
"""

import logging
from datetime import datetime

from ai.memory import pipeline
from ai.memory.chroma_store import ChromaMemoryStore
from ai.memory.models import Memory, MemoryScope, MemoryUpdateResult, ScoredMemory
from etl.embeddings import get_embeddings

logger = logging.getLogger(__name__)

# ScoredMemory.score = (1 + cosine) / 2; 0.9 ~ cosine 0.8 — same-statement
# rewordings/corrections clear it, merely related facts ("likes tea" vs
# "likes coffee") don't.
DEDUPE_THRESHOLD = 0.9


class MemoryManager:
    """Orchestrates memory extraction, dedupe-by-similarity and recall."""

    def __init__(self, vector_store: ChromaMemoryStore) -> None:
        self._vector = vector_store

    def add(self, user_message: str, assistant_message: str, scope: MemoryScope) -> MemoryUpdateResult:
        """Extract facts from one exchange, then replace-or-add each."""
        facts = pipeline.extract_facts(user_message, assistant_message, scope)
        result = MemoryUpdateResult()
        if not facts:
            return result

        embeddings = get_embeddings().embed_documents([f.content for f in facts])
        for fact, embedding in zip(facts, embeddings, strict=True):
            nearest = self._vector.search(embedding, scope, top_k=1)
            if nearest and nearest[0].score >= DEDUPE_THRESHOLD:
                memory = nearest[0].memory
                memory.content = fact.content
                memory.metadata.confidence = fact.confidence
                memory.metadata.updated_at = datetime.utcnow()
                result.updated.append(memory.id)
            else:
                memory = Memory.new(fact.content, scope, fact.confidence)
                result.added.append(memory.id)
            memory.embedding = embedding
            self._vector.upsert([memory])
        return result

    def get_context(self, query: str, scope: MemoryScope, top_k: int = 8) -> str:
        """Formatted memory context for system-prompt injection.

        Never raises — a Chroma hiccup degrades to no memory recall instead of breaking the chat
        request.
        """
        try:
            query_embedding = get_embeddings().embed_query(query)
            memories: list[ScoredMemory] = self._vector.search(query_embedding, scope, top_k=top_k)
            return pipeline.synthesize(memories)
        except Exception as e:
            logger.warning("memory context fetch failed, continuing without it error=%s", e)
            return ""
