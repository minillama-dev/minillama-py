#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY=""
for cand in python3 python3.13 python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)' >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  fi
done

if [ -z "$PY" ]; then
  echo "Python 3.10+ is required." >&2
  if [ "$(uname -s)" = "Darwin" ]; then
    echo "Install via Homebrew: brew install python@3.12" >&2
  else
    echo "Install via your package manager (e.g. sudo apt install python3 python3-venv python3-pip)" >&2
  fi
  exit 1
fi

exec "$PY" install.py "$@"
