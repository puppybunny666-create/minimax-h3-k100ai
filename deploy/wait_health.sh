#!/usr/bin/env bash
set -euo pipefail
PORT=${H3_PORT:-30010}
TIMEOUT=${H3_START_TIMEOUT:-600}
START=$(date +%s)
until curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health"; do
  if (( $(date +%s) - START >= TIMEOUT )); then
    echo "H3 health check timed out after ${TIMEOUT}s" >&2
    exit 1
  fi
  sleep 3
done
echo
echo "H3_HEALTHY port=$PORT"
