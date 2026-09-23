"""MemoryManager — orchestrates Extract -> Search -> Update -> Store on
ChromaDB (vectors). Sync port of AIF-Remembrane's memory/manager.py
(vector half only — no entity graph).
"""

import logging

from backend.memory import pipeline
from backend.memory.chroma_store import ChromaMemoryStore
from backend.memory.models import Memory, MemoryScope, MemoryUpdateResult, OperationType, ScoredMemory
from backend.retrieval import get_embeddings

logger = logging.getLogger(__name__)


class MemoryManager:
    def __init__(self, vector_store: ChromaMemoryStore) -> None:
        self._vector = vector_store

    def add(self, user_message: str, assistant_message: str, scope: MemoryScope) -> MemoryUpdateResult:
        """Full pipeline: Extract -> Search -> Update/Delete -> Store."""
        facts = pipeline.extract_facts(user_message, assistant_message, scope)
        if not facts:
            return MemoryUpdateResult()

        combined_query = " ".join(fact.content for fact in facts)
        existing_memories = self._search(combined_query, scope, top_k=20)

        operations = pipeline.compute_operations(facts, existing_memories)
        self._embed_operations(operations)
        return self._apply_operations(operations, scope)

    def search(self, query: str, scope: MemoryScope, top_k: int = 10) -> list[ScoredMemory]:
        return self._search(query, scope, top_k=top_k)

    def get_context(self, query: str, scope: MemoryScope, top_k: int = 8) -> str:
        """Formatted memory context for system-prompt injection. Never raises —
        a Chroma hiccup degrades to no memory recall instead of breaking the
        chat request."""
        try:
            memories = self._search(query, scope, top_k=top_k)
            return pipeline.synthesize(memories)
        except Exception as e:
            logger.warning("memory context fetch failed, continuing without it error=%s", e)
            return ""

    def get_all(self, scope: MemoryScope) -> list[Memory]:
        return self._vector.get_all(scope)

    def delete_all(self, scope: MemoryScope) -> int:
        return self._vector.delete_all(scope)

    # ── internal ──────────────────────────────────────────────────────────

    def _search(self, query: str, scope: MemoryScope, top_k: int) -> list[ScoredMemory]:
        query_embedding = get_embeddings().embed_query(query)
        return self._vector.search(query_embedding, scope, top_k=top_k)

    def _embed_operations(self, operations: list) -> None:
        contents, indices = [], []
        for i, op in enumerate(operations):
            if op.action in (OperationType.ADD, OperationType.UPDATE):
                contents.append(op.merged_content or op.fact.content)
                indices.append(i)
        if not contents:
            return
        try:
            embeddings = get_embeddings().embed_documents(contents)
            for idx, embedding in zip(indices, embeddings):
                operations[idx].fact.embedding = embedding
        except Exception as e:
            logger.warning("embedding failed, memories stored without vectors error=%s", e)

    def _apply_operations(self, operations: list, scope: MemoryScope) -> MemoryUpdateResult:
        result = MemoryUpdateResult()
        to_upsert: list[Memory] = []

        for op in operations:
            if op.action == OperationType.SKIP:
                result.skipped += 1
                continue

            if op.action == OperationType.DELETE and op.target_id:
                self._vector.delete([op.target_id])
                result.deleted.append(op.target_id)
                new_mem = Memory.new(op.fact.content, scope, op.fact.memory_type, op.fact.confidence)
                new_mem.embedding = op.fact.embedding
                to_upsert.append(new_mem)
                result.added.append(new_mem.id)

            elif op.action == OperationType.UPDATE and op.target_id:
                content = op.merged_content or op.fact.content
                existing = self._vector.get_by_id(op.target_id)
                if existing:
                    existing.content = content
                    existing.metadata.confidence = op.fact.confidence
                    existing.embedding = op.fact.embedding
                    to_upsert.append(existing)
                    result.updated.append(op.target_id)
                else:
                    new_mem = Memory.new(content, scope, op.fact.memory_type, op.fact.confidence)
                    new_mem.embedding = op.fact.embedding
                    to_upsert.append(new_mem)
                    result.added.append(new_mem.id)

            elif op.action == OperationType.ADD:
                new_mem = Memory.new(op.fact.content, scope, op.fact.memory_type, op.fact.confidence)
                new_mem.embedding = op.fact.embedding
                to_upsert.append(new_mem)
                result.added.append(new_mem.id)

        if to_upsert:
            self._vector.upsert(to_upsert)
        logger.info("memory update applied user_id=%s %s", scope.user_id, result.summary())
        return result
