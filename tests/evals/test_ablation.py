from types import SimpleNamespace as NS

import evals.ablation as abl


def test_run_compares_configs(tmp_path, monkeypatch):
    questions = [
        {"question": "q1", "type": "t", "chunk": "c", "expected": {"A"}},
        {"question": "q2", "type": "t", "chunk": "c", "expected": {"A", "B"}},
    ]
    monkeypatch.setattr(abl, "load_questions", lambda: questions)
    monkeypatch.setattr(abl, "REPORT_JSON", tmp_path / "a.json")
    monkeypatch.setattr(abl, "REPORT_MD", tmp_path / "a.md")

    def fake_search(kb, query, k, strategy, rerank):
        order = {"dense": ["X", "A"], "bm25": ["A", "X"], "hybrid": ["A", "B"]}[strategy]
        if rerank:
            order = ["B", "A"]
        return [NS(metadata={"source": f"{s}.md"}) for s in order][:k]

    report = abl.run(10, list(abl.CONFIGS), search=fake_search)
    cfg = report["configs"]
    assert cfg["dense"]["mrr"] == 0.5 and cfg["bm25"]["mrr"] == 1.0
    assert cfg["hybrid"]["multi_doc_all_covered@10"] == 1.0 and cfg["dense"]["multi_doc_all_covered@10"] == 0.0
    assert cfg["hybrid+rerank"]["recall@1"] == 0.5
    md = (tmp_path / "a.md").read_text()
    assert md.count("\n| ") == 5 and "hybrid+rerank" in md
