from langchain_core.documents import Document

from ai.retrieval import _filter_by_period, _parse_query_period, _rrf_merge


def test_parse_query_period_requires_both_year_and_quarter():
    assert _parse_query_period("Apple revenue in Q1 2026") == (2026, 1)
    assert _parse_query_period("Apple revenue in 2026") is None
    assert _parse_query_period("Apple revenue in Q1") is None
    assert _parse_query_period("Apple revenue") is None


def test_filter_by_period_keeps_matching_and_untagged_docs():
    docs = [
        Document("a", metadata={"fiscal_year": 2026, "fiscal_quarter": 1}),
        Document("b", metadata={"fiscal_year": 2026, "fiscal_quarter": 2}),
        Document("c", metadata={}),  # non-quarterly KB, no fiscal metadata at all
    ]
    kept = _filter_by_period(docs, 2026, 1)
    assert [d.page_content for d in kept] == ["a", "c"]


def test_rrf_merge_ranks_docs_present_in_multiple_lists_higher():
    doc_a = Document("a", metadata={"source": "a.pdf", "chunk_index": 0})
    doc_b = Document("b", metadata={"source": "b.pdf", "chunk_index": 0})
    doc_c = Document("c", metadata={"source": "c.pdf", "chunk_index": 0})

    dense = [doc_a, doc_b]  # a ranks higher than b
    sparse = [doc_b, doc_c]  # b ranks higher than c

    merged = _rrf_merge([dense, sparse], k=3)

    # b appears (rank 1) in both lists, so it should out-score a and c, which
    # each appear in only one list.
    assert [d.page_content for d in merged] == ["b", "a", "c"]


def test_rrf_merge_dedups_same_doc_across_lists():
    doc_a = Document("a", metadata={"source": "a.pdf", "chunk_index": 0})
    merged = _rrf_merge([[doc_a], [doc_a]], k=5)
    assert len(merged) == 1


def test_rrf_merge_respects_k():
    docs = [Document(str(i), metadata={"source": "x.pdf", "chunk_index": i}) for i in range(5)]
    merged = _rrf_merge([docs], k=2)
    assert len(merged) == 2


# ── Strategies and rerank ────────────────────────────────────────────────────

import ai.retrieval as retrieval_mod  # noqa: E402


class _FakeIndex:
    def __init__(self, docs):
        self.docs = docs

    def similarity_search(self, query, k):
        return self.docs[:k]


class _FakeBM25:
    def __init__(self, scores):
        self.scores = scores

    def get_scores(self, tokens):
        return self.scores


def _docs(*names):
    return [Document(n, metadata={"source": f"{n}.md", "chunk_index": 0}) for n in names]


def _patch(monkeypatch, bm25=True):
    dense = _docs("a", "b", "c")
    sparse_docs = _docs("c", "d", "a")
    monkeypatch.setattr(retrieval_mod, "load_index", lambda kb: _FakeIndex(dense))
    bundle = {"bm25": _FakeBM25([3.0, 2.0, 1.0]), "docs": sparse_docs} if bm25 else None
    monkeypatch.setattr(retrieval_mod, "load_bm25_or_none", lambda kb: bundle)


def _names(docs):
    return [d.page_content for d in docs]


def test_search_strategies(monkeypatch):
    _patch(monkeypatch)
    assert _names(retrieval_mod.search("kb", "q", k=2, strategy="dense", rerank=False)) == ["a", "b"]
    assert _names(retrieval_mod.search("kb", "q", k=2, strategy="bm25", rerank=False)) == ["c", "d"]
    # a and c are in both lists, so hybrid puts them first
    assert _names(retrieval_mod.search("kb", "q", k=2, strategy="hybrid", rerank=False)) == ["a", "c"]


def test_search_falls_back_to_dense_without_bm25(monkeypatch):
    _patch(monkeypatch, bm25=False)
    assert _names(retrieval_mod.search("kb", "q", k=2, strategy="bm25", rerank=False)) == ["a", "b"]


def test_search_rerank_reorders_candidates(monkeypatch):
    _patch(monkeypatch)
    seen = {}

    def fake_rerank(query, docs, k):
        seen["pool"] = _names(docs)
        return sorted(docs, key=lambda d: d.page_content, reverse=True)[:k]

    monkeypatch.setattr(retrieval_mod, "rerank_docs", fake_rerank)
    assert _names(retrieval_mod.search("kb", "q", k=2, strategy="hybrid", rerank=True)) == ["d", "c"]
    assert set(seen["pool"]) == {"a", "b", "c", "d"}  # reranker sees the whole fused pool
