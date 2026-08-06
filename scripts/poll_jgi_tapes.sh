#!/bin/bash
# Poll JGI tape restoration requests; non-blocking status log.
set -euo pipefail
REPO=/global/scratch/users/krishijaladi/petal-benchmark
LOG="$REPO/data/logs/tape_poll_20260805.md"
set -a; source "$REPO/.env" 2>/dev/null || true; set +a
AUTH="${JGI_TOKEN:-}"
case "$AUTH" in Bearer\ *) ;; *) [[ -n "$AUTH" ]] && AUTH="Bearer $AUTH" ;; esac

mkdir -p "$(dirname "$LOG")"
{
  echo "# JGI tape poll — $(date -Is)"
  echo ""
  for REQ in 660288 660174; do
    echo "## Request $REQ"
    URL="https://files.jgi.doe.gov/request_archived_files/requests/${REQ}"
    if [[ -z "$AUTH" ]]; then
      echo "- status: SKIP (no JGI_TOKEN)"
      continue
    fi
    BODY=$(curl -sS -L -H "Authorization: $AUTH" "$URL" 2>&1) || BODY="curl_failed"
    echo '```json'
    echo "$BODY" | head -c 8000
    echo ''
    echo '```'
    echo ""
  done
} > "$LOG"
echo "Wrote $LOG"
