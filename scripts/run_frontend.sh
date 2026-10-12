#!/usr/bin/env bash
# Frontend: the Streamlit UI on :8501 (the Next.js alternative is run_frontend_next.sh).
# The backend must be running on :8000 — see run_backend.sh.
# Usage: scripts/run_frontend.sh [extra streamlit args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ensure_venv
exec streamlit run frontend/app.py --server.port "${STREAMLIT_PORT:-8501}" "$@"
