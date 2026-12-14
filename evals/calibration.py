"""Check the LLM judge against a human: export judged claims, label them, measure agreement.

    scripts/run_eval.sh answers export-labels --n 50   # -> data/raw/docugami/judge_labels.csv
    # fill the `human` column with yes / partial / no (look at the passages column)
    scripts/run_eval.sh answers calibrate              # agreement, Cohen's kappa, confusion matrix

Kappa corrects raw agreement for chance; above ~0.6 is usually read as substantial agreement.
Report it next to the judge's numbers so a reader knows how far to trust them.
"""

import csv
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

from evals.judge import MAX_PASSAGE_CHARS
from evals.retrieval import RAW

logger = logging.getLogger(__name__)

LABELS_CSV = RAW / "judge_labels.csv"
LABELS = ("yes", "partial", "no")
FIELDS = ("id", "mode", "question", "claim", "passages", "judge", "human")
SEED = 7  # same sample on every export

# ── Export ───────────────────────────────────────────────────────────────────


def export_labels(report_path: Path, n: int, out: Path = LABELS_CSV) -> int:
    """Write `n` randomly chosen judged claims to a CSV with an empty `human` column."""
    if not report_path.exists():
        raise SystemExit(f"{report_path} not found - run `scripts/run_eval.sh answers run` first.")
    claims = json.loads(report_path.read_text())["claims"]
    sample = random.Random(SEED).sample(claims, min(n, len(claims)))  # noqa: S311  # nosec B311
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, c in enumerate(sample, 1):
            passages = "\n\n".join(f"[{k}] {v[:MAX_PASSAGE_CHARS]}" for k, v in c["passages"].items())
            writer.writerow(
                {
                    "id": i,
                    "mode": c["mode"],
                    "question": c["question"],
                    "claim": c["claim"],
                    "passages": passages,
                    "judge": c["supported"],
                    "human": "",
                }
            )
    logger.info("wrote %d claims to %s; fill the `human` column (yes/partial/no)", len(sample), out)
    return len(sample)


# ── Agreement ────────────────────────────────────────────────────────────────


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for (judge, human) label pairs; None if undefined."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    judge_counts, human_counts = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(judge_counts[label] * human_counts[label] for label in LABELS) / (n * n)
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


def agreement(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Raw agreement, kappa and a judge-by-human confusion matrix."""
    n = len(pairs)
    return {
        "n": n,
        "agreement": round(sum(1 for a, b in pairs if a == b) / n, 4) if n else None,
        "kappa": cohen_kappa(pairs),
        "confusion": {j: {h: sum(1 for a, b in pairs if (a, b) == (j, h)) for h in LABELS} for j in LABELS},
    }


def calibrate(path: Path = LABELS_CSV) -> dict[str, Any]:
    """Read the labelled CSV and log how well the judge agrees with the human labels."""
    if not path.exists():
        raise SystemExit(f"{path} not found - run `scripts/run_eval.sh answers export-labels` first.")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = [
        (r["judge"].strip().lower(), r["human"].strip().lower()) for r in rows if r["human"].strip().lower() in LABELS
    ]
    result = agreement(pairs)
    (RAW / "judge_calibration.json").write_text(json.dumps(result, indent=2))
    logger.info(
        "judge vs human on %d labelled claims: agreement %s, kappa %s", *map(result.get, ("n", "agreement", "kappa"))
    )
    logger.info("confusion (rows judge, cols human): %s", result["confusion"])
    return result
