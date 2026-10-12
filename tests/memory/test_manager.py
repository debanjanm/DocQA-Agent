from backend.memory import manager as manager_module
from backend.memory.manager import MemoryManager
from backend.memory.models import ExtractedFact, Memory, MemoryScope, ScoredMemory

SCOPE = MemoryScope(user_id="u1", agent_id="docqa")


class _FakeStore:
    def __init__(self, nearest_score: float | None = None):
        self.nearest = Memory.new("old fact", SCOPE) if nearest_score is not None else None
        self.nearest_score = nearest_score
        self.upserted: list[Memory] = []

    def search(self, embedding, scope, top_k=10):
        return [ScoredMemory(self.nearest, self.nearest_score)] if self.nearest else []

    def upsert(self, memories):
        self.upserted.extend(memories)


class _FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.0] for _ in texts]


def _manager(monkeypatch, store, facts):
    monkeypatch.setattr(manager_module.pipeline, "extract_facts", lambda *a, **k: facts)
    monkeypatch.setattr(manager_module, "get_embeddings", lambda: _FakeEmbeddings())
    return MemoryManager(store)


def test_no_facts_stores_nothing(monkeypatch):
    store = _FakeStore()
    result = _manager(monkeypatch, store, []).add("hi", "hello", SCOPE)
    assert store.upserted == [] and result.summary() == {"added": 0, "updated": 0}


def test_novel_fact_is_added(monkeypatch):
    store = _FakeStore()
    result = _manager(monkeypatch, store, [ExtractedFact(content="likes tea")]).add("u", "a", SCOPE)
    assert result.summary() == {"added": 1, "updated": 0}
    assert store.upserted[0].content == "likes tea"


def test_below_threshold_neighbor_is_still_added(monkeypatch):
    store = _FakeStore(nearest_score=manager_module.DEDUPE_THRESHOLD - 0.05)
    result = _manager(monkeypatch, store, [ExtractedFact(content="likes coffee")]).add("u", "a", SCOPE)
    assert result.summary() == {"added": 1, "updated": 0}
    assert store.upserted[0].id != store.nearest.id


def test_near_duplicate_replaces_existing_memory(monkeypatch):
    store = _FakeStore(nearest_score=0.97)
    result = _manager(monkeypatch, store, [ExtractedFact(content="name is Sarah", confidence=0.8)]).add("u", "a", SCOPE)
    assert result.summary() == {"added": 0, "updated": 1}
    assert store.upserted[0].id == store.nearest.id
    assert store.upserted[0].content == "name is Sarah"
    assert store.upserted[0].metadata.confidence == 0.8
