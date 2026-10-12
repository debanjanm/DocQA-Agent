"""Offline retrieval eval on Docugami's sec-10-q set (MIT): 20 quarterly-report PDFs for
AAPL/AMZN/INTC/MSFT/NVDA and 195 human-reviewed questions.

Scores the real `backend.knowledge.retrieval.search()` against the files each answer was
written from. No LLM, no API key. The PDFs go through the normal ETL into their own KB
(`sec-10q-eval`), so the eval covers the PDF path (not the SEC HTML path).

    scripts/run_eval.sh fetch                  # PDFs + qna_data.csv -> data/raw/docugami/
    scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
    scripts/run_etl.sh load --kb sec-10q-eval
    scripts/run_eval.sh run [--k 10]           # scores search(), writes a JSON report
"""

import argparse
import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from etl.common import atomic_write, looks_like_pdf, make_session
from etl.logging_config import configure_logging
from etl.paths import RAW_DIR

logger = logging.getLogger(__name__)

KB_SLUG = "sec-10q-eval"
RAW = RAW_DIR / "docugami"
QNA_CSV = RAW / "qna_data.csv"
REPORT = RAW / "report.json"
BASE_URL = "https://raw.githubusercontent.com/docugami/KG-RAG-datasets/main/sec-10-q/data/v1"
TICKERS = ("AAPL", "AMZN", "INTC", "MSFT", "NVDA")
PERIODS = ("2022 Q3", "2023 Q1", "2023 Q2", "2023 Q3")
CUTOFFS = (1, 3, 5, 10)

_SOURCES_RE = re.compile(r"SOURCE\(S\):(.*)", re.DOTALL)
_PDF_NAME_RE = re.compile(r"\d{4} Q\d [A-Z]+(?=\.pdf)")


def expected_sources(answer: str) -> set[str]:
    """File stems named on the answer's `SOURCE(S):` line, e.g. {'2023 Q3 AAPL'}."""
    match = _SOURCES_RE.search(answer)
    return set(_PDF_NAME_RE.findall(match.group(1))) if match else set()


def load_questions(path: Path = QNA_CSV) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    questions = [
        {"question": r["Question"], "type": r["Question Type"], "chunk": r["Source Chunk Type"],
         "expected": expected_sources(r["Answer"])}
        for r in rows
    ]
    return [q for q in questions if q["expected"]]  # 2 of 195 answers name no source file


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
    n = len(results)
    out = {"n": n, "mrr": round(sum(1 / r["first_hit"] for r in results if r["first_hit"]) / n, 4)}
    for k in CUTOFFS:
        out[f"recall@{k}"] = round(sum(1 for r in results if r["first_hit"] and r["first_hit"] <= k) / n, 4)
        out[f"all_covered@{k}"] = round(sum(1 for r in results if r["all_covered_at"] and r["all_covered_at"] <= k) / n, 4)
    return out


def fetch() -> None:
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
    from backend.knowledge.retrieval import search  # heavy import (embeddings), only when scoring

    configure_logging(plain=True)
    logging.getLogger("backend").setLevel(logging.WARNING)  # one INFO line per search is noise here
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
    report = {name: summarize(rs) for name, rs in groups.items()}
    report["misses"] = [{"question": r["question"], "expected": sorted(r["expected"])} for r in results if not r["first_hit"]]
    REPORT.write_text(json.dumps(report, indent=2))

    cols = [f"recall@{c}" for c in CUTOFFS if c <= k] + ["mrr"] + [f"all_covered@{c}" for c in CUTOFFS if c <= k]
    logger.info("%-42s %4s  %s", "", "n", "  ".join(f"{c:>13}" for c in cols))
    for name, s in report.items():
        if name != "misses":
            logger.info("%-42s %4d  %s", name, s["n"], "  ".join(f"{s[c]:>13.3f}" for c in cols))
    logger.info("%d questions with no expected file in top %d (listed in the report)", len(report["misses"]), k)
    logger.info("report: %s", REPORT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline retrieval eval on Docugami sec-10-q.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="Download the PDFs and Q&A CSV.")
    p = sub.add_parser("run", help="Score search() against the ground truth.")
    p.add_argument("--k", type=int, default=10, help="Passages retrieved per question (default 10).")
    args = parser.parse_args()
    fetch() if args.cmd == "fetch" else run(args.k)


if __name__ == "__main__":
    main()
