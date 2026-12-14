"""Answer-quality metrics: claims, faithfulness, citation precision/recall, source match.

Pure functions over one answer (no model calls of their own; the judge is passed in), so they
are unit-tested with a fake judge. Definitions follow the ALCE citation-eval idea:

- **faithfulness**: mean claim support against the retrieved passages (yes 1, partial 0.5, no 0).
  A claim with citations is checked against its cited passages; an uncited claim against all.
- **citation_recall**: share of claims with at least one citation that supports them.
- **citation_precision**: share of (claim, citation) pairs where the cited passage supports the claim.
- **citation_coverage**: share of claims that carry any citation (no judge).
- **citation_validity**: share of cited numbers that were really retrieved (no judge).
- **source_precision / source_recall**: cited files vs the dataset's expected files (no judge).
"""

import re
from typing import Any

from ai.agent.citations import CitationLog, cited_numbers
from evals.judge import CORRECT_SCORE, SUPPORT_SCORE, Judge

# ── Claims ───────────────────────────────────────────────────────────────────

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(\"'*\d])")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_STEM_RE = re.compile(r"\d{4} Q\d [A-Z]+")
MIN_CLAIM_WORDS = 4


def strip_sources(answer: str) -> str:
    """The answer without its Sources footer."""
    return answer.split("\n\n**Sources**")[0]


def split_claims(answer: str) -> list[str]:
    """Split an answer into checkable claims: sentences and bullet items, minus questions and fragments."""
    claims = []
    for line in strip_sources(answer).splitlines():
        line = _BULLET_RE.sub("", line).strip().strip("*").strip()
        for sentence in _SENTENCE_RE.split(line):
            sentence = sentence.strip()
            words = re.sub(r"\[\d+\]", "", sentence).split()
            if len(words) >= MIN_CLAIM_WORDS and not sentence.endswith("?") and not sentence.endswith(":"):
                claims.append(sentence)
    return claims


# ── Per-answer scoring ───────────────────────────────────────────────────────


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def judge_claims(claims: list[str], citations: CitationLog, judge: Judge) -> list[dict[str, Any]]:
    """Judge every claim against its cited passages (or all retrieved ones if it cites none)."""
    retrieved = {n: citations.passage(n) or "" for n in citations.numbers()}
    rows = []
    for claim in claims:
        cited = cited_numbers(claim)
        valid = [n for n in cited if n in retrieved]
        passages = {n: retrieved[n] for n in valid} if valid else retrieved
        verdict = judge.judge_claim(claim, passages)
        supporting = [n for n in verdict.supporting_citations if n in valid]
        rows.append(
            {
                "claim": claim,
                "cited": cited,
                "supported": verdict.supported,
                "supporting_citations": supporting,
                "reason": verdict.reason,
                "passages": passages,
            }
        )
    return rows


def claim_metrics(rows: list[dict[str, Any]], retrieved: set[int]) -> dict[str, float | None]:
    """Faithfulness and citation metrics from judged claim rows."""
    all_cited = [n for r in rows for n in r["cited"]]
    return {
        "claims": len(rows),
        "faithfulness": _mean([SUPPORT_SCORE[r["supported"]] for r in rows]),
        "citation_recall": _ratio(sum(1 for r in rows if r["supporting_citations"]), len(rows)),
        "citation_precision": _ratio(sum(len(r["supporting_citations"]) for r in rows), len(all_cited)),
        "citation_coverage": _ratio(sum(1 for r in rows if r["cited"]), len(rows)),
        "citation_validity": _ratio(sum(1 for n in all_cited if n in retrieved), len(all_cited)),
    }


def source_metrics(answer: str, citations: CitationLog, expected: set[str]) -> dict[str, float | None]:
    """File-level precision/recall of the answer's cited sources against the expected files."""
    cited_files = set()
    for n in cited_numbers(strip_sources(answer)):
        label = citations.label(n)
        if label:
            cited_files |= set(_STEM_RE.findall(label))
    hits = len(cited_files & expected)
    return {"source_precision": _ratio(hits, len(cited_files)), "source_recall": _ratio(hits, len(expected))}


def score_answer(
    question: dict[str, Any], answer: str, citations: CitationLog, judge: Judge
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """All metrics for one answer, plus the judged claim rows (kept for calibration)."""
    rows = judge_claims(split_claims(answer), citations, judge)
    correctness = judge.judge_answer(question["question"], question["reference"], strip_sources(answer))
    metrics = {
        **claim_metrics(rows, set(citations.numbers())),
        **source_metrics(answer, citations, question["expected"]),
        "correctness": CORRECT_SCORE[correctness.verdict],
    }
    return metrics, rows


# ── Aggregation ──────────────────────────────────────────────────────────────

METRICS = (
    "correctness",
    "faithfulness",
    "citation_precision",
    "citation_recall",
    "citation_coverage",
    "citation_validity",
    "source_precision",
    "source_recall",
)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of each metric over questions where it is defined, plus counts."""
    out: dict[str, Any] = {"n": len(results), "errors": sum(1 for r in results if r.get("error"))}
    ok = [r for r in results if not r.get("error")]
    for name in METRICS:
        out[name] = _mean([r["metrics"][name] for r in ok if r["metrics"].get(name) is not None])
    return out
