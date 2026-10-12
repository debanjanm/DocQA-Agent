# Sourced by the run_*.sh scripts. Moves to the repo root and provides ensure_venv.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Creates .venv if missing and (re)installs requirements.txt (+ etl/requirements.txt) only when they changed.
ensure_venv() {
  if [ ! -d .venv ]; then
    echo ">> creating .venv"
    python3 -m venv .venv
  fi
  local stamp=".venv/.requirements.sha" current
  current="$(cat requirements.txt etl/requirements.txt | shasum | cut -d' ' -f1)"
  if [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$current" ]; then
    echo ">> installing requirements.txt"
    .venv/bin/pip install -q --disable-pip-version-check -r requirements.txt
    echo "$current" > "$stamp"
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
}
