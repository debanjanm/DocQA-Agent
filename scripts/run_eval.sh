#!/usr/bin/env bash
# Offline retrieval eval on Docugami sec-10-q (creates .venv and installs deps on first run).
#
#   scripts/run_eval.sh fetch                                        # PDFs + Q&A -> data/raw/docugami/
#   scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
#   scripts/run_etl.sh load --kb sec-10q-eval
#   scripts/run_eval.sh run [--k 10]                                 # Recall@k, MRR; report in data/raw/docugami/report.json
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

[ $# -ge 1 ] || { sed -n "2,8p" "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

ensure_venv
exec python -m evals.retrieval "$@"
