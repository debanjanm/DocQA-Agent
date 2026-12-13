"""Fail if any Python source file reaches the line limit (keeps modules small)."""

import sys
from pathlib import Path

LIMIT = 400
ROOTS = ("ai", "backend", "etl", "evals", "examples", "frontend", "scripts", "tests")


def main() -> int:
    """Print files at or over the limit; exit 1 if any."""
    repo = Path(__file__).resolve().parent.parent
    too_long = []
    for root in ROOTS:
        for path in sorted((repo / root).rglob("*.py")):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            if lines >= LIMIT:
                too_long.append((path.relative_to(repo), lines))
    for path, lines in too_long:
        print(f"{path}: {lines} lines (limit {LIMIT})")
    return 1 if too_long else 0


if __name__ == "__main__":
    sys.exit(main())
