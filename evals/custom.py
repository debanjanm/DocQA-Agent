"""Retrieval eval on your own questions, against any KB already built under data/kbs/.

    python -m evals.custom --kb my-kb --questions evals/my_questions.jsonl [--k 10]

One JSON object per line:

    {"question": "What was Q3 net revenue?", "expected": ["2023 Q3 AAPL"], "type": "numeric"}

`expected` lists file stems (the source filename without extension) that hold the answer;
`type` is optional and adds a per-type breakdown. Scoring is the same as evals.retrieval
(recall@k, MRR, all_covered@k, file-level), run through the real `search()`. No LLM.
Report: artifacts/custom_report.json.
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

from etl.logging_config import configure_logging
from etl.paths import RAW_DIR
from evals.retrieval import CUTOFFS, score, summarize

logger = logging.getLogger(__name__)
REPORT = RAW_DIR.parent.parent / "artifacts" / "custom_report.json"


def load_questions(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("question") or not row.get("expected"):
            raise ValueError(f"{path}:{n}: needs 'question' and a non-empty 'expected' list")
        out.append({"question": row["question"], "expected": set(row["expected"]), "type": row.get("type", "all")})
    return out


def evaluate(kb: str, questions: list[dict], k: int, search) -> dict:
    results = []
    for q in questions:
        docs = search(kb, q["question"], k=k)
        retrieved = [Path(d.metadata.get("source", "")).stem for d in docs]
        results.append({**q, **score(retrieved, q["expected"])})
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups["ALL"].append(r)
        groups[f"type: {r['type']}"].append(r)
    report = {name: summarize(rs) for name, rs in groups.items()}
    report["misses"] = [{"question": r["question"], "expected": sorted(r["expected"])} for r in results if not r["first_hit"]]
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval eval on your own questions.")
    ap.add_argument("--kb", required=True, help="KB slug under data/kbs/")
    ap.add_argument("--questions", required=True, type=Path, help="JSONL file, see module docstring")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    configure_logging(plain=True)
    from backend.knowledge.retrieval import search  # heavy import, only when scoring

    logging.getLogger("backend").setLevel(logging.WARNING)
    report = evaluate(args.kb, load_questions(args.questions), args.k, search)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    cols = [f"recall@{c}" for c in CUTOFFS if c <= args.k] + ["mrr"]
    for name, s in report.items():
        if name != "misses":
            logger.info("%-30s n=%-4d %s", name, s["n"], "  ".join(f"{c}={s[c]:.3f}" for c in cols))
    logger.info("%d questions missed in top %d; report: %s", len(report["misses"]), args.k, REPORT)


if __name__ == "__main__":
    main()
