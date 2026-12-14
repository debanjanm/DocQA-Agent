"""Answer-level eval on Docugami sec-10-q: correctness, faithfulness, citation quality, cost.

Runs the real agent (Instant and/or Deep) on a sample of questions, traces each run (latency,
searches, tokens, cost) and scores the answer with `evals.answer_metrics` and an LLM judge.
Needs the `sec-10q-eval` KB (see `evals/retrieval.py`) and OPENROUTER_API_KEY; costs tokens
for both the agent and the judge.

    scripts/run_eval.sh answers run [--sample 20] [--modes instant,deep] [--type all]
    scripts/run_eval.sh answers export-labels [--n 50]   # sample judged claims for hand labels
    scripts/run_eval.sh answers calibrate                # judge vs your labels: agreement, kappa
"""

import argparse
import csv
import json
import logging
from datetime import UTC, datetime
from typing import Any

from ai.agent.citations import CitationLog
from ai.agent.run import answer
from ai.config import get_settings
from ai.observability import Trace, summarize_traces
from etl.logging_config import configure_logging
from evals.answer_metrics import METRICS, aggregate, score_answer
from evals.judge import Judge, LLMJudge
from evals.retrieval import KB_SLUG, QNA_CSV, RAW, expected_sources

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

REPORT_JSON = RAW / "answer_report.json"
REPORT_MD = RAW / "answer_report.md"
PERF_COLS = ("p50_ms", "p95_ms", "avg_searches", "avg_input_tokens", "avg_output_tokens", "avg_cost_usd")

# ── Questions ────────────────────────────────────────────────────────────────


def reference_answer(raw: str) -> str:
    """The dataset answer without its trailing SOURCE(S) line."""
    return raw.split("SOURCE(S):")[0].strip()


def load_qa(qtype: str = "all", sample: int = 20) -> list[dict[str, Any]]:
    """An evenly spaced, reproducible sample of questions with reference answers and expected files."""
    with open(QNA_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pool = [
        {
            "question": r["Question"],
            "type": r["Question Type"],
            "reference": reference_answer(r["Answer"]),
            "expected": expected_sources(r["Answer"]),
        }
        for r in rows
        if qtype == "all" or r["Question Type"] == qtype
    ]
    pool = [q for q in pool if q["expected"]]
    step = max(1, len(pool) // max(sample, 1))
    return pool[::step][:sample]


# ── Run ──────────────────────────────────────────────────────────────────────


def eval_one(question: dict[str, Any], mode: str, judge: Judge) -> tuple[dict[str, Any], list[dict], dict]:
    """Ask the agent one question, score the answer. Returns (result row, judged claims, trace dict)."""
    citations, trace = CitationLog(), Trace("eval", mode=mode, kb=KB_SLUG)
    row: dict[str, Any] = {"question": question["question"], "type": question["type"], "mode": mode}
    claims: list[dict] = []
    try:
        text = answer(KB_SLUG, question["question"], mode=mode, citations=citations, trace=trace)
        trace.finish()
        row["answer"] = text
        row["metrics"], claims = score_answer(question, text, citations, judge)
    except Exception as exc:  # one bad call must not lose the whole run
        logger.warning("[%s] failed: %s", mode, exc)
        trace.finish(error=type(exc).__name__)
        row["error"], row["metrics"] = str(exc), {}
    row["trace"] = trace.summary()
    return row, [{**c, "question": question["question"], "mode": mode} for c in claims], trace.to_dict()


def run(modes: list[str], sample: int, qtype: str, judge: Judge | None = None) -> dict[str, Any]:
    """Evaluate each mode on the same questions; write JSON + Markdown reports and return the summary."""
    questions = load_qa(qtype, sample)
    judge = judge or LLMJudge()
    logger.info("answer eval: %d questions (%s) x modes %s", len(questions), qtype, modes)
    results, claims, traces = [], [], []
    for mode in modes:
        for i, q in enumerate(questions, 1):
            row, judged, trace = eval_one(q, mode, judge)
            results.append(row)
            claims += judged
            traces.append(trace)
            logger.info("[%s %d/%d] %s", mode, i, len(questions), row.get("metrics") or row.get("error"))
    summary = build_summary(results, traces, modes, judge)
    REPORT_JSON.write_text(json.dumps({"summary": summary, "results": results, "claims": claims}, indent=2))
    REPORT_MD.write_text(to_markdown(summary))
    logger.info("\n%s", to_markdown(summary))
    logger.info("reports: %s, %s", REPORT_JSON, REPORT_MD)
    return summary


def build_summary(results: list[dict], traces: list[dict], modes: list[str], judge: Judge) -> dict[str, Any]:
    """Quality metrics and cost/latency per mode, with run metadata."""
    settings = get_settings()
    perf = summarize_traces(traces)["by_mode"]
    judge_trace = getattr(judge, "trace", None)
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "dataset": "Docugami sec-10-q",
        "models": {"instant": settings.router_easy_model, "deep": settings.router_hard_model},
        "judge_model": getattr(judge, "model", type(judge).__name__),
        "judge_cost_usd": judge_trace.totals()["cost_usd"] if judge_trace else None,
        "rerank": settings.rerank_enabled,
        "by_mode": {
            m: {**aggregate([r for r in results if r["mode"] == m]), **perf.get(m, {})} for m in modes if m in perf
        },
    }


# ── Report ───────────────────────────────────────────────────────────────────


def _fmt(value: Any, col: str) -> str:
    if value is None:
        return "n/a"
    if col.endswith("_ms"):
        return f"{value / 1000:.1f}s"
    if col.endswith("cost_usd"):
        return f"${value:.4f}"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def to_markdown(summary: dict[str, Any]) -> str:
    """README-ready tables: quality metrics and cost/latency, one row per mode."""
    lines = [
        f"Answer eval, {summary['dataset']}, {summary['date']}. Judge: `{summary['judge_model']}` "
        f"(judge cost {_fmt(summary['judge_cost_usd'], 'cost_usd')}). Rerank: {summary['rerank']}.",
        "",
    ]
    for cols in (("n",) + METRICS, PERF_COLS):
        lines.append("| mode | " + " | ".join(cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for mode, stats in summary["by_mode"].items():
            model = summary["models"].get(mode, "")
            lines.append(f"| {mode} (`{model}`) | " + " | ".join(_fmt(stats.get(c), c) for c in cols) + " |")
        lines.append("")
    return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    from evals.calibration import calibrate, export_labels

    parser = argparse.ArgumentParser(description="Answer-level eval (LLM judge) on Docugami sec-10-q.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="Run the agent and score its answers; costs tokens.")
    p.add_argument("--modes", default="instant,deep")
    p.add_argument("--sample", type=int, default=20, help="Questions per mode (default 20).")
    p.add_argument("--type", default="all", help='Question type, e.g. "Multi-Doc RAG" (default all).')
    e = sub.add_parser("export-labels", help="Write a CSV of judged claims to label by hand.")
    e.add_argument("--n", type=int, default=50)
    sub.add_parser("calibrate", help="Compare the judge with your hand labels.")
    args = parser.parse_args()

    configure_logging(plain=True)
    for noisy in ("ai", "backend", "deepagents", "langchain", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.cmd == "run":
        if not QNA_CSV.exists():
            raise SystemExit("qna_data.csv missing - run `scripts/run_eval.sh fetch` first.")
        run(args.modes.split(","), args.sample, args.type)
    elif args.cmd == "export-labels":
        export_labels(REPORT_JSON, args.n)
    else:
        calibrate()


if __name__ == "__main__":
    main()
