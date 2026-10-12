#!/usr/bin/env bash
# Data pipelines (creates .venv and installs deps on first run).
#
#   scripts/run_pipeline.sh sec    --tickers AAPL,MSFT --forms 10-Q,10-K --start-year 2025 --end-year 2026 --kb sec-filings
#   scripts/run_pipeline.sh arxiv  --topic "retrieval augmented generation" --count 10 --kb papers
#   scripts/run_pipeline.sh ingest --kb sec-filings [--rebuild]
#
# Typical flow: download into a KB with --kb <slug>, then ingest that slug.
# `sec` needs SEC_EDGAR_CONTACT_EMAIL (SEC rejects requests without it) — set it in .env or export it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() { sed -n "2,9p" "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }

[ $# -ge 1 ] || usage
command="$1"; shift
case "$command" in
  sec)    module=download_sec ;;
  arxiv)  module=download_arxiv ;;
  ingest) module=ingest ;;
  -h|--help|help) usage 0 ;;
  *) echo "unknown pipeline: $command" >&2; usage ;;
esac

ensure_venv
if [ -f .env ]; then set -a; source .env; set +a; fi
exec python -m "backend.offline_pipeline.$module" "$@"
