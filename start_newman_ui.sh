#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
HOST="${NEWMAN_UI_HOST:-127.0.0.1}"
PORT="${NEWMAN_UI_PORT:-7865}"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "ERROR: .venv/bin/python not found in $(pwd)" >&2
  exit 1
fi

echo "Starting Newman RT3 Studio at http://${HOST}:${PORT} ..."
exec .venv/bin/python web_newman.py --host "$HOST" --port "$PORT" --open
