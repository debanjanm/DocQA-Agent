#!/usr/bin/env bash
# Alternative Next.js frontend on :3000 (installs node_modules on first run / when the lockfile changes).
# The backend must be running on :8000 — see run_backend.sh.
# Usage: scripts/run_frontend_next.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd frontend-web

stamp="node_modules/.lock.sha"
current="$(shasum package-lock.json | cut -d' ' -f1)"
if [ ! -d node_modules ] || [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$current" ]; then
  echo ">> installing npm dependencies"
  npm install --no-audit --no-fund
  echo "$current" > "$stamp"
fi

exec npm run dev
