import ast
from pathlib import Path

from evals.retrieval import expected_sources, score, summarize

ROOT = Path(__file__).resolve().parents[2]


def test_expected_sources_reads_source_line_only():
    answer = "Sales rose (SOURCE: 2022 Q3 AAPL.pdf).\n\nSOURCE(S): 2023 Q1 AAPL.pdf, 2023 Q2 AAPL.pdf"
    assert expected_sources(answer) == {"2023 Q1 AAPL", "2023 Q2 AAPL"}
    assert expected_sources("no sources here") == set()


def test_score_first_hit_and_coverage():
    s = score(["a", "x", "b", "a"], {"a", "b"})
    assert s == {"first_hit": 1, "all_covered_at": 3}
    assert score(["x", "y"], {"a"}) == {"first_hit": None, "all_covered_at": None}


def test_summarize_recall_and_mrr():
    r = summarize([{"first_hit": 1, "all_covered_at": 1}, {"first_hit": 4, "all_covered_at": None}])
    assert r["recall@1"] == 0.5 and r["recall@5"] == 1.0 and r["mrr"] == 0.625 and r["all_covered@5"] == 0.5


def test_nothing_imports_evals():
    for pkg in ("etl", "backend"):
        for path in (ROOT / pkg).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not any(n == "evals" or n.startswith("evals.") for n in names), path
