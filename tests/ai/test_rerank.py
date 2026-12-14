from langchain_core.documents import Document

import ai.rerank as rerank_mod


class FakeCrossEncoder:
    def predict(self, pairs):
        return [len(passage) for _query, passage in pairs]  # longer passage = more relevant


def test_rerank_docs_orders_by_score_and_keeps_k(monkeypatch):
    monkeypatch.setattr(rerank_mod, "get_reranker", lambda name: FakeCrossEncoder())
    docs = [Document("aa"), Document("aaaa"), Document("a")]
    assert [d.page_content for d in rerank_mod.rerank_docs("q", docs, 2)] == ["aaaa", "aa"]
    assert rerank_mod.rerank_docs("q", [], 3) == []
