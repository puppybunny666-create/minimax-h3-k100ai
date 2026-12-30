#!/usr/bin/env bash
set -euo pipefail
# Bracketed patterns avoid matching the stop script's own command line.
pkill -f '[s]glang serve' 2>/dev/null || true
pkill -f '[s]gl_diffusion' 2>/dev/null || true

for _ in {1..30}; do
  if ! pgrep -f '[s]glang serve|[s]gl_diffusion' >/dev/null 2>&1; then
    echo "H3_STOPPED"
    exit 0
  fi
  sleep 1
done
echo "H3 processes are still present after 30s; not forcing a new start" >&2
exit 1
