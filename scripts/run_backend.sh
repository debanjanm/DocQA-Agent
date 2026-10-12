#!/usr/bin/env bash
# Backend API on :8000 (creates .venv and installs deps on first run).
# Usage: scripts/run_backend.sh [extra uvicorn args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [ ! -f .env ]; then
  echo "No .env in the repo root. Create it (see .env.example for the variables) with your OPENROUTER_API_KEY, then rerun." >&2
  exit 1
fi

ensure_venv
exec uvicorn backend.online_pipeline.main:app --reload --port "${PORT:-8000}" "$@"
