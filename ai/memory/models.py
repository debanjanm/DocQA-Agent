"""Data model for the memory layer, ported from AIF-Remembrane's models/memory.py."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MemoryScope:
    """Ownership/visibility scope of a memory.

    user_id and agent_id both filter retrieval (see to_filter). run_id tags a memory with the conversation
    it came from for provenance but is never used to filter — recall spans every conversation, not just
    the one a fact was learned in.
    """

    user_id: str
    agent_id: str | None = None
    run_id: str | None = None

    def to_filter(self) -> dict:
        """Chroma `where` filter for recall: user and agent, never run."""
        conditions: list[dict] = [{"user_id": {"$eq": self.user_id}}]
        if self.agent_id:
            conditions.append({"agent_id": {"$eq": self.agent_id}})
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def to_metadata(self) -> dict:
        """Scope fields to store on each memory's metadata."""
        return {"user_id": self.user_id, "agent_id": self.agent_id or "", "run_id": self.run_id or ""}


@dataclass
class MemoryMetadata:
    """Stored metadata for one memory: scope, confidence and timestamps."""

    scope: MemoryScope
    confidence: float = 1.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        """Flatten scope, confidence and timestamps into Chroma metadata."""
        return {
            **self.scope.to_metadata(),
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class Memory:
    """One stored fact about the user."""

    id: str
    content: str
    metadata: MemoryMetadata
    embedding: list[float] | None = None

    @classmethod
    def new(cls, content: str, scope: MemoryScope, confidence: float = 1.0) -> "Memory":
        """Create a memory with a fresh id and current timestamps."""
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            metadata=MemoryMetadata(scope=scope, confidence=confidence),
        )


@dataclass
class ScoredMemory:
    """A recalled memory with its similarity score (0-1)."""

    memory: Memory
    score: float  # 0.0-1.0 similarity


@dataclass
class ExtractedFact:
    """A fact the extraction LLM pulled from a conversation turn."""

    content: str
    confidence: float = 1.0


@dataclass
class MemoryUpdateResult:
    """Counts of what one `MemoryManager.add` call did."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """Counts as a dict, for logging."""
        return {"added": len(self.added), "updated": len(self.updated)}
