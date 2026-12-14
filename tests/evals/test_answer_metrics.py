from langchain_core.documents import Document

from ai.agent.citations import CitationLog
from evals.answer_metrics import aggregate, claim_metrics, score_answer, source_metrics, split_claims
from evals.judge import ClaimVerdict, CorrectnessVerdict


class FakeJudge:
    """Supports a claim when a passage it was given shares the claim's number token."""

    def __init__(self):
        self.calls = []

    def judge_claim(self, claim, passages):
        self.calls.append((claim, sorted(passages)))
        support = [n for n, text in passages.items() if any(tok in text for tok in claim.split() if tok.isdigit())]
        return ClaimVerdict(supported="yes" if support else "no", supporting_citations=support)

    def judge_answer(self, question, reference, answer):
        return CorrectnessVerdict(verdict="correct" if reference in answer else "incorrect")


def _log():
    log = CitationLog()
    log.add(Document("Apple revenue was 90 billion.", metadata={"source": "2023 Q3 AAPL.md", "chunk_index": 0}))
    log.add(Document("Intel cut 5 thousand jobs.", metadata={"source": "2023 Q3 INTC.md", "chunk_index": 0}))
    return log


def test_split_claims_drops_sources_questions_and_fragments():
    text = (
        "Apple revenue was 90 billion [1]. Intel cut 5 thousand jobs [2].\n"
        "- Bullet claim with enough words [1]\nOk.\nWhich quarter do you mean?\n\n**Sources**\n- [1] x"
    )
    assert split_claims(text) == [
        "Apple revenue was 90 billion [1].",
        "Intel cut 5 thousand jobs [2].",
        "Bullet claim with enough words [1]",
    ]


def test_score_answer_end_to_end():
    answer = "Apple revenue was 90 billion [1]. Intel cut 5 thousand jobs [1]. Nvidia grew 300 percent [7]."
    q = {"question": "q", "reference": "90 billion", "expected": {"2023 Q3 AAPL"}}
    judge = FakeJudge()
    metrics, rows = score_answer(q, answer, _log(), judge)
    assert metrics["claims"] == 3
    # claim 2 cites [1] but its fact is in [2]; claim 3 cites an unretrieved [7] -> judged against all passages
    assert judge.calls[2] == ("Nvidia grew 300 percent [7].", [1, 2])
    assert metrics["citation_precision"] == round(1 / 3, 4)
    assert metrics["citation_recall"] == round(1 / 3, 4)
    assert metrics["faithfulness"] == round(1 / 3, 4)
    assert metrics["citation_validity"] == round(2 / 3, 4) and metrics["citation_coverage"] == 1.0
    assert metrics["source_precision"] == 1.0 and metrics["source_recall"] == 1.0
    assert metrics["correctness"] == 1.0
    assert rows[0]["supporting_citations"] == [1]


def test_claim_metrics_with_no_citations():
    rows = [{"cited": [], "supported": "partial", "supporting_citations": []}]
    m = claim_metrics(rows, retrieved={1})
    assert m["faithfulness"] == 0.5 and m["citation_precision"] is None and m["citation_coverage"] == 0.0


def test_source_metrics_counts_wrong_files():
    m = source_metrics("A [1] and B [2].", _log(), {"2023 Q3 AAPL", "2023 Q2 AAPL"})
    assert m == {"source_precision": 0.5, "source_recall": 0.5}


def test_aggregate_skips_errors_and_undefined():
    results = [
        {"metrics": {"correctness": 1.0, "citation_precision": None}},
        {"metrics": {"correctness": 0.0, "citation_precision": 0.5}},
        {"metrics": {}, "error": "boom"},
    ]
    agg = aggregate(results)
    assert agg["n"] == 3 and agg["errors"] == 1
    assert agg["correctness"] == 0.5 and agg["citation_precision"] == 0.5 and agg["faithfulness"] is None
