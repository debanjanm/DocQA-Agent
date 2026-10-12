#!/usr/bin/env bash
# ETL: Extract -> Transform -> Load (creates .venv and installs deps on first run).
#
#   scripts/run_etl.sh extract sec   --tickers AAPL,MSFT --forms 10-Q,10-K --start-year 2025 --end-year 2026
#   scripts/run_etl.sh extract arxiv --topic "retrieval augmented generation" --count 10
#   scripts/run_etl.sh transform     --src data/raw/sec --kb sec-10q [--force]
#   scripts/run_etl.sh load          --kb sec-10q [--rebuild]
#
# Flow: extract (raw files in data/raw/) -> transform (clean Markdown in data/kbs/<slug>/) -> load (search index).
# `extract sec` needs SEC_EDGAR_CONTACT_EMAIL (SEC rejects requests without it) — set it in .env or export it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() { sed -n "2,10p" "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }

[ $# -ge 1 ] || usage
stage="$1"; shift
case "$stage" in
  extract)
    [ $# -ge 1 ] || usage
    source_name="$1"; shift
    case "$source_name" in
      sec)   module=etl.extract.download_sec ;;
      arxiv) module=etl.extract.download_arxiv ;;
      *) echo "unknown source: $source_name (sec | arxiv)" >&2; usage ;;
    esac ;;
  transform) module=etl.transform.build_kb ;;
  load)      module=etl.load.ingest ;;
  -h|--help|help) usage 0 ;;
  *) echo "unknown stage: $stage" >&2; usage ;;
esac

ensure_venv
if [ -f .env ]; then set -a; source .env; set +a; fi
exec python -m "$module" "$@"
