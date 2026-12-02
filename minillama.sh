#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "MiniLlama is not installed. Run ./install.sh first." >&2
  exit 1
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
exec "$PY" -m minillama "$@"
