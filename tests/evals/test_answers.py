import evals.answers as answers_mod
from evals.judge import ClaimVerdict, CorrectnessVerdict, format_passages


class FakeJudge:
    model = "fake-judge"

    def judge_claim(self, claim, passages):
        return ClaimVerdict(supported="yes", supporting_citations=list(passages)[:1])

    def judge_answer(self, question, reference, answer):
        return CorrectnessVerdict(verdict="partial")


def _write_csv(path):
    path.write_text(
        "Question,Question Type,Source Chunk Type,Answer\n"
        '"What was revenue?",Single-Doc RAG,Text,"90 billion. SOURCE(S): 2023 Q3 AAPL.pdf"\n'
        '"Compare jobs?",Multi-Doc RAG,Text,"Fewer. SOURCE(S): 2023 Q3 INTC.pdf, 2023 Q2 INTC.pdf"\n'
        '"No source?",Single-Doc RAG,Text,"Unknown."\n'
    )


def test_load_qa_filters_and_strips_source_line(tmp_path, monkeypatch):
    csv_path = tmp_path / "qna.csv"
    _write_csv(csv_path)
    monkeypatch.setattr(answers_mod, "QNA_CSV", csv_path)
    qs = answers_mod.load_qa("all", 10)
    assert [q["reference"] for q in qs] == ["90 billion.", "Fewer."]
    assert answers_mod.load_qa("Multi-Doc RAG", 10)[0]["expected"] == {"2023 Q3 INTC", "2023 Q2 INTC"}


def test_run_writes_reports_with_quality_and_cost(tmp_path, monkeypatch):
    from langchain_core.documents import Document

    from ai.observability import LLMCall

    csv_path = tmp_path / "qna.csv"
    _write_csv(csv_path)
    monkeypatch.setattr(answers_mod, "QNA_CSV", csv_path)
    monkeypatch.setattr(answers_mod, "REPORT_JSON", tmp_path / "r.json")
    monkeypatch.setattr(answers_mod, "REPORT_MD", tmp_path / "r.md")

    def fake_answer(kb, question, *, mode, citations, trace):
        if question.startswith("Compare"):
            raise RuntimeError("model down")
        citations.add(Document("Revenue was 90 billion.", metadata={"source": "2023 Q3 AAPL.md", "chunk_index": 0}))
        trace.add_llm_call(LLMCall("m", 100, 10, 5.0, 0.001))
        return "Revenue was 90 billion dollars [1].\n\n**Sources**\n- [1] 2023 Q3 AAPL.md"

    monkeypatch.setattr(answers_mod, "answer", fake_answer)
    summary = answers_mod.run(["instant"], 10, "all", judge=FakeJudge())
    stats = summary["by_mode"]["instant"]
    assert stats["n"] == 2 and stats["errors"] == 1
    assert stats["correctness"] == 0.5 and stats["citation_precision"] == 1.0 and stats["source_recall"] == 1.0
    assert stats["avg_cost_usd"] == 0.0005  # the failed question made no priced calls
    md = (tmp_path / "r.md").read_text()
    assert "| instant (`" in md and "fake-judge" in md


def test_format_passages_truncates_and_caps():
    text = format_passages({i: "x" * 5000 for i in range(1, 30)})
    assert text.count("[") == 15 and len(text.split("\n\n")[0]) < 1600
