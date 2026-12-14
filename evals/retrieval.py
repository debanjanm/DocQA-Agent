"""Offline retrieval eval on Docugami's sec-10-q set (MIT).

20 quarterly-report PDFs for AAPL/AMZN/INTC/MSFT/NVDA and 195 human-reviewed questions.

Scores the real `ai.retrieval.search()` against the files each answer was
written from. No LLM, no API key. The PDFs go through the normal ETL into their own KB
(`sec-10q-eval`), so the eval covers the PDF path (not the SEC HTML path).

    scripts/run_eval.sh fetch                  # PDFs + qna_data.csv -> data/raw/docugami/
    scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
    scripts/run_etl.sh load --kb sec-10q-eval
    scripts/run_eval.sh run [--k 10]           # scores search(), writes a JSON report
    scripts/run_eval.sh run --agent            # runs the real agent (Instant vs Deep); needs OPENROUTER_API_KEY, costs tokens
"""

import argparse
import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ai.config import get_settings
from etl.common import atomic_write, looks_like_pdf, make_session
from etl.logging_config import configure_logging
from etl.paths import RAW_DIR

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

KB_SLUG = "sec-10q-eval"
RAW = RAW_DIR / "docugami"
QNA_CSV = RAW / "qna_data.csv"
REPORT = RAW / "report.json"
AGENT_REPORT = RAW / "agent_report.json"
BASE_URL = "https://raw.githubusercontent.com/docugami/KG-RAG-datasets/main/sec-10-q/data/v1"
TICKERS = ("AAPL", "AMZN", "INTC", "MSFT", "NVDA")
PERIODS = ("2022 Q3", "2023 Q1", "2023 Q2", "2023 Q3")
CUTOFFS = (1, 3, 5, 10)

_SOURCES_RE = re.compile(r"SOURCE\(S\):(.*)", re.DOTALL)
_PDF_NAME_RE = re.compile(r"\d{4} Q\d [A-Z]+(?=\.pdf)")
_STEM_RE = re.compile(r"\d{4} Q\d [A-Z]+")


# ── Questions ────────────────────────────────────────────────────────────────


def expected_sources(answer: str) -> set[str]:
    """File stems named on the answer's `SOURCE(S):` line, e.g. {'2023 Q3 AAPL'}."""
    match = _SOURCES_RE.search(answer)
    return set(_PDF_NAME_RE.findall(match.group(1))) if match else set()


def load_questions(path: Path = QNA_CSV) -> list[dict]:
    """Read the sec-10-q questions with their expected source files."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    questions = [
        {
            "question": r["Question"],
            "type": r["Question Type"],
            "chunk": r["Source Chunk Type"],
            "expected": expected_sources(r["Answer"]),
        }
        for r in rows
    ]
    return [q for q in questions if q["expected"]]  # 2 of 195 answers name no source file


# ── Scoring ──────────────────────────────────────────────────────────────────


def score(retrieved: list[str], expected: set[str]) -> dict:
    """`retrieved` = source stems of the returned passages, in rank order. Ranks are passage positions."""
    first = next((i for i, s in enumerate(retrieved, 1) if s in expected), None)
    covered, all_at = set(), None
    for i, s in enumerate(retrieved, 1):
        covered |= {s} & expected
        if covered == expected:
            all_at = i
            break
    return {"first_hit": first, "all_covered_at": all_at}


def summarize(results: list[dict]) -> dict:
    """Recall@k, MRR and all-covered@k over a set of scored questions."""
    n = len(results)
    out = {"n": n, "mrr": round(sum(1 / r["first_hit"] for r in results if r["first_hit"]) / n, 4)}
    for k in CUTOFFS:
        out[f"recall@{k}"] = round(sum(1 for r in results if r["first_hit"] and r["first_hit"] <= k) / n, 4)
        out[f"all_covered@{k}"] = round(
            sum(1 for r in results if r["all_covered_at"] and r["all_covered_at"] <= k) / n, 4
        )
    return out


# ── Retrieval eval ───────────────────────────────────────────────────────────


def fetch() -> None:
    """Download the sec-10-q PDFs and question file."""
    configure_logging(plain=True)
    session = make_session("DocQA-Agent eval (github.com/debanjanm/DocQA-Agent)")
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [("qna_data.csv", QNA_CSV)] + [
        (f"docs/{p} {t}.pdf".replace(" ", "%20"), RAW / f"{p} {t}.pdf") for p in PERIODS for t in TICKERS
    ]
    for remote, dest in jobs:
        if dest.exists():
            continue
        data = session.get(f"{BASE_URL}/{remote}").content
        if dest.suffix == ".pdf" and not looks_like_pdf(data):
            raise SystemExit(f"{remote}: not a PDF, aborting")
        atomic_write(dest, data)
        logger.info("downloaded %s (%d KB)", dest.name, len(data) // 1024)
    logger.info("next: scripts/run_etl.sh transform --src data/raw/docugami --kb %s", KB_SLUG)
    logger.info("      scripts/run_etl.sh load --kb %s", KB_SLUG)


def run(k: int) -> None:
    """Score search() on every question and write the JSON report."""
    from ai.retrieval import search  # heavy import (embeddings), only when scoring

    configure_logging(plain=True)
    logging.getLogger("ai").setLevel(logging.WARNING)  # one INFO line per search is noise here
    if not QNA_CSV.exists():
        raise SystemExit("qna_data.csv missing - run `scripts/run_eval.sh fetch` first.")
    questions = load_questions()
    results = []
    for q in questions:
        docs = search(KB_SLUG, q["question"], k=k)
        retrieved = [Path(d.metadata.get("source", "")).stem for d in docs]
        results.append({**q, **score(retrieved, q["expected"])})

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups["ALL"].append(r)
        groups[f"type: {r['type']}"].append(r)
        groups[f"chunk: {r['chunk']}"].append(r)
    report: dict[str, Any] = {name: summarize(rs) for name, rs in groups.items()}
    report["misses"] = [
        {"question": r["question"], "expected": sorted(r["expected"])} for r in results if not r["first_hit"]
    ]
    REPORT.write_text(json.dumps(report, indent=2))

    cols = [f"recall@{c}" for c in CUTOFFS if c <= k] + ["mrr"] + [f"all_covered@{c}" for c in CUTOFFS if c <= k]
    logger.info("%-42s %4s  %s", "", "n", "  ".join(f"{c:>13}" for c in cols))
    for name, s in report.items():
        if name != "misses":
            logger.info("%-42s %4d  %s", name, s["n"], "  ".join(f"{s[c]:>13.3f}" for c in cols))
    logger.info("%d questions with no expected file in top %d (listed in the report)", len(report["misses"]), k)
    logger.info("report: %s", REPORT)


# ── Agent eval ───────────────────────────────────────────────────────────────


def ask_agent(question: str, mode: str) -> dict:
    """Run the real agent on one question and record every search it makes.

    Wraps the `search` the agent's tool calls (module attribute), so nothing in ai changes.
    """
    from ai.agent import agent as agent_mod
    from ai.agent.citations import CitationLog

    searches: list[list[str]] = []
    real_search = agent_mod.search

    def recording_search(kb_slug: str, query: str, k: int = 6, **kwargs: Any) -> list[Document]:
        docs = real_search(kb_slug, query, k=k, **kwargs)
        searches.append([Path(d.metadata.get("source", "")).stem for d in docs])
        return docs

    agent_mod.search = recording_search  # type: ignore[assignment]
    try:
        log = CitationLog()
        result = agent_mod.make_kb_agent(KB_SLUG, mode=mode, citations=log).invoke(
            {"messages": [{"role": "user", "content": question}]}
        )
    finally:
        agent_mod.search = real_search
    content = result["messages"][-1].content
    answer = content if isinstance(content, str) else "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return {"searches": searches, "answer": answer, "cited": set(_STEM_RE.findall(log.footer(answer)))}


def agent_row(out: dict, expected: set[str]) -> dict:
    """Did the agent retrieve and cite every expected source for one question?"""
    retrieved = {s for srcs in out["searches"] for s in srcs}
    return {
        "searches": len(out["searches"]),
        "retrieved_all": expected <= retrieved,
        "cited_all": expected <= out["cited"],
        "cited_any": bool(expected & out["cited"]),
    }


def summarize_agent(rows: list[dict]) -> dict:
    """Aggregate agent rows into rates."""
    n = len(rows) or 1
    return {
        "n": len(rows),
        "avg_searches": round(sum(r["searches"] for r in rows) / n, 2),
        "retrieved_all": round(sum(r["retrieved_all"] for r in rows) / n, 3),
        "cited_all": round(sum(r["cited_all"] for r in rows) / n, 3),
        "cited_any": round(sum(r["cited_any"] for r in rows) / n, 3),
        "errors": sum(1 for r in rows if r.get("error")),
    }


def run_agent(modes: list[str], sample: int, qtype: str) -> None:
    """Run the real agent on a sample of questions per mode and write a report."""
    configure_logging(plain=True)
    for noisy in ("ai", "backend", "deepagents", "langchain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not get_settings().openrouter_api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Export it (or put it in .env) - --agent calls real models.")
    pool = [q for q in load_questions() if q["type"] == qtype]
    step = max(1, len(pool) // sample)
    questions = pool[::step][:sample]  # evenly spaced, so reruns use the same questions
    logger.info(
        "agent eval: %d '%s' questions x modes %s (about %d model runs)",
        len(questions),
        qtype,
        modes,
        len(questions) * len(modes),
    )

    report: dict = {}
    for mode in modes:
        rows = []
        for i, q in enumerate(questions, 1):
            try:
                row = agent_row(ask_agent(q["question"], mode), q["expected"])
            except Exception as e:  # one bad call must not lose the whole run
                logger.warning("[%s %d/%d] failed: %s", mode, i, len(questions), e)
                row = {"searches": 0, "retrieved_all": False, "cited_all": False, "cited_any": False, "error": str(e)}
            rows.append(row)
            logger.info(
                "[%s %d/%d] searches=%d retrieved_all=%s cited_all=%s",
                mode,
                i,
                len(questions),
                row["searches"],
                row["retrieved_all"],
                row["cited_all"],
            )
        report[mode] = summarize_agent(rows)
    AGENT_REPORT.write_text(json.dumps(report, indent=2))

    cols = ["n", "avg_searches", "retrieved_all", "cited_all", "cited_any", "errors"]
    logger.info("%-10s %s", "", "  ".join(f"{c:>13}" for c in cols))
    for mode, s in report.items():
        logger.info("%-10s %s", mode, "  ".join(f"{s[c]:>13}" for c in cols))
    logger.info("report: %s", AGENT_REPORT)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Offline retrieval eval on Docugami sec-10-q.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="Download the PDFs and Q&A CSV.")
    p = sub.add_parser("run", help="Score search() against the ground truth.")
    p.add_argument("--k", type=int, default=10, help="Passages retrieved per question (default 10).")
    p.add_argument("--agent", action="store_true", help="Run the real agent instead of bare search(); costs tokens.")
    p.add_argument("--modes", default="instant,deep", help="With --agent: modes to compare (default instant,deep).")
    p.add_argument("--sample", type=int, default=30, help="With --agent: questions per mode (default 30).")
    p.add_argument(
        "--type", default="Multi-Doc RAG", help="With --agent: question type to sample (default Multi-Doc RAG)."
    )
    args = parser.parse_args()
    if args.cmd == "fetch":
        fetch()
    elif args.agent:
        run_agent(args.modes.split(","), args.sample, args.type)
    else:
        run(args.k)


if __name__ == "__main__":
    main()
