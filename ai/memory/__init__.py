"""Cross-agent memory layer.

Long-term facts about the user, extracted from every conversation and injected into every agent's system
prompt.

Backed by ChromaDB (vectors, local embeddings). Ported from AIF-Remembrane's
Mem0-architecture pipeline (vector half only — no entity graph). See
manager.py for the orchestrator, models.py for the data shapes.

Usage:
    from ai.memory import get_memory_manager
    manager = get_memory_manager()
    context = manager.get_context(query, scope)
"""

import logging

from ai.memory.chroma_store import ChromaMemoryStore
from ai.memory.manager import MemoryManager

logger = logging.getLogger(__name__)

_manager: MemoryManager | None = None


def get_memory_manager() -> MemoryManager:
    """Return the process-wide MemoryManager, creating it on first use."""
    global _manager
    if _manager is None:
        _manager = MemoryManager(ChromaMemoryStore())
        logger.info("memory manager ready")
    return _manager
