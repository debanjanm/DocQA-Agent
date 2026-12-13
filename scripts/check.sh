#!/usr/bin/env bash
# Run every CI quality gate locally, in CI order. Usage: scripts/check.sh [--fix]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PKGS="ai backend etl evals examples frontend scripts"
if [ "${1:-}" = "--fix" ]; then
  black .
  ruff check . --fix
fi
black --check .
ruff check .
mypy $PKGS
complexipy -q $PKGS tests --max-complexity-allowed 15
python scripts/check_file_length.py
bandit -q -r ai backend etl evals examples frontend -c pyproject.toml
pytest -q
