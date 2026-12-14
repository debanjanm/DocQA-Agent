"""Retrieval ablation on Docugami sec-10-q: dense vs BM25 vs hybrid (RRF) vs hybrid + rerank.

Same questions, same index, same metrics as `evals/retrieval.py`; only the retrieval strategy
changes. No LLM, no API key (the reranker is a local cross-encoder).

    scripts/run_eval.sh ablation [--k 10] [--configs dense,bm25,hybrid,hybrid+rerank]

Writes data/raw/docugami/ablation.json and a README-ready ablation.md.
"""

import argparse
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ai.config import get_settings
from etl.logging_config import configure_logging
from evals.retrieval import CUTOFFS, KB_SLUG, QNA_CSV, RAW, load_questions, score, summarize

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

REPORT_JSON = RAW / "ablation.json"
REPORT_MD = RAW / "ablation.md"
CONFIGS: dict[str, tuple[str, bool]] = {
    "dense": ("dense", False),
    "bm25": ("bm25", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
}
SearchFn = Callable[..., list[Document]]

# ── Run ──────────────────────────────────────────────────────────────────────


def run_config(questions: list[dict], strategy: str, rerank: bool, k: int, search: SearchFn) -> dict[str, Any]:
    """Score one retrieval configuration over every question; adds mean latency per query."""
    results, elapsed = [], 0.0
    for q in questions:
        t0 = time.monotonic()
        docs = search(KB_SLUG, q["question"], k=k, strategy=strategy, rerank=rerank)
        elapsed += time.monotonic() - t0
        retrieved = [Path(d.metadata.get("source", "")).stem for d in docs]
        results.append({**q, **score(retrieved, q["expected"])})
    multi = [r for r in results if len(r["expected"]) > 1]
    out = summarize(results)
    out["ms_per_query"] = round(elapsed / max(len(questions), 1) * 1000, 1)
    out["multi_doc_all_covered@10"] = summarize(multi)["all_covered@10"] if multi else None
    return out


def run(k: int, names: list[str], search: SearchFn | None = None) -> dict[str, Any]:
    """Run each named configuration; write JSON and Markdown reports and return them."""
    if search is None:
        from ai.retrieval import search as real_search  # heavy import (embeddings), only when scoring

        search = real_search
    questions = load_questions()
    report: dict[str, Any] = {
        "date": datetime.now(UTC).date().isoformat(),
        "k": k,
        "questions": len(questions),
        "reranker": get_settings().reranker_model,
        "configs": {},
    }
    for name in names:
        strategy, rerank = CONFIGS[name]
        logger.info("running %s on %d questions...", name, len(questions))
        report["configs"][name] = run_config(questions, strategy, rerank, k, search)
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    REPORT_MD.write_text(to_markdown(report))
    logger.info("\n%s", to_markdown(report))
    logger.info("reports: %s, %s", REPORT_JSON, REPORT_MD)
    return report


# ── Report ───────────────────────────────────────────────────────────────────


def to_markdown(report: dict[str, Any]) -> str:
    """One row per configuration: recall@k, MRR, multi-doc coverage and latency."""
    cols = [f"recall@{c}" for c in CUTOFFS if c <= report["k"]] + ["mrr", "multi_doc_all_covered@10", "ms_per_query"]
    lines = [
        f"Retrieval ablation, Docugami sec-10-q ({report['questions']} questions), {report['date']}. "
        f"Reranker: `{report['reranker']}`.",
        "",
        "| config | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for name, stats in report["configs"].items():
        cells = ["n/a" if stats.get(c) is None else f"{stats[c]:.3f}" for c in cols[:-1]]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {stats['ms_per_query']:.0f} |")
    return "\n".join(lines) + "\n"


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Retrieval ablation: dense vs BM25 vs hybrid vs hybrid+rerank.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--configs", default=",".join(CONFIGS), help=f"Comma list from {', '.join(CONFIGS)}.")
    args = parser.parse_args()
    configure_logging(plain=True)
    logging.getLogger("ai").setLevel(logging.WARNING)
    if not QNA_CSV.exists():
        raise SystemExit("qna_data.csv missing - run `scripts/run_eval.sh fetch` first.")
    names = args.configs.split(",")
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config(s): {unknown}")
    run(args.k, names)


if __name__ == "__main__":
    main()
