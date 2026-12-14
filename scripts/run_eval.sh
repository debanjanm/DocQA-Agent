#!/usr/bin/env bash
# Offline retrieval eval on Docugami sec-10-q (creates .venv and installs deps on first run).
#
#   scripts/run_eval.sh fetch                                        # PDFs + Q&A -> data/raw/docugami/
#   scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
#   scripts/run_etl.sh load --kb sec-10q-eval
#   scripts/run_eval.sh run [--k 10]                                 # Recall@k, MRR; report in data/raw/docugami/report.json
#   scripts/run_eval.sh run --agent [--sample 30] [--modes instant,deep]   # real agent, needs OPENROUTER_API_KEY, costs tokens
#   scripts/run_eval.sh ablation [--k 10]                            # dense vs bm25 vs hybrid vs hybrid+rerank
#   scripts/run_eval.sh answers run|export-labels|calibrate          # LLM-judged answer quality + cost; costs tokens
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

[ $# -ge 1 ] || { sed -n "2,10p" "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

ensure_venv
if [ -f .env ]; then set -a; source .env; set +a; fi
case "$1" in
  ablation) shift; exec python -m evals.ablation "$@" ;;
  answers)  shift; exec python -m evals.answers "$@" ;;
  *)        exec python -m evals.retrieval "$@" ;;
esac
