import json
from types import SimpleNamespace

from evals.custom import evaluate, load_questions


def test_custom_eval_scores_with_stub_search(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"question": "a?", "expected": ["doc1"], "type": "x"},
        {"question": "b?", "expected": ["doc2"]},
    ]))

    def search(kb, q, k):
        src = {"a?": ["doc9", "doc1"], "b?": ["doc7"]}[q]
        return [SimpleNamespace(metadata={"source": f"/kb/{s}.pdf"}) for s in src]

    report = evaluate("kb", load_questions(f), 5, search)
    assert report["ALL"]["n"] == 2
    assert report["ALL"]["recall@3"] == 0.5
    assert report["ALL"]["mrr"] == 0.25
    assert report["misses"][0]["question"] == "b?"
