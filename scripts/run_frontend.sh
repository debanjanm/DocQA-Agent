#!/usr/bin/env bash
# Frontend: the Streamlit UI on :8501.
# The backend must be running on :8000 — see run_backend.sh.
# Usage: scripts/run_frontend.sh [extra streamlit args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ensure_venv
cd frontend  # Streamlit reads .streamlit/config.toml from the working directory
exec streamlit run app.py --server.port "${STREAMLIT_PORT:-8501}" "$@"
