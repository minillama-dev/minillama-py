#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "MiniLlama is not installed yet. Run ./install.sh first." >&2
  exit 1
fi

OS_NAME="$(uname -s)"
USE_TRAY=0
if [ "$OS_NAME" = "Darwin" ] || [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
  if "$PY" -c 'import pystray; from PIL import Image' >/dev/null 2>&1; then
    USE_TRAY=1
  fi
fi

if [ "$USE_TRAY" = "1" ]; then
  nohup "$PY" -m minillama daemon >/dev/null 2>&1 &
else
  nohup "$PY" -m minillama serve --no-tray >/dev/null 2>&1 &
fi

ML_PORT="11434"
READY=0
for _ in $(seq 1 60); do
  ML_PORT="$("$PY" -c 'from minillama import config; print(int(config.load().get("port", 11434)))' 2>/dev/null || echo 11434)"
  if "$PY" -c "import json, urllib.request; r=json.loads(urllib.request.urlopen('http://127.0.0.1:${ML_PORT}/healthz', timeout=1).read()); assert r.get('service')=='minillama' and r.get('status')=='ok'" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" != "1" ]; then
  echo "MiniLlama did not become ready on http://127.0.0.1:${ML_PORT}/" >&2
  echo "Run: $PY -m minillama serve" >&2
  exit 1
fi

URL="http://127.0.0.1:${ML_PORT}/"
echo "MiniLlama is running at $URL"
if [ "$OS_NAME" = "Darwin" ] && command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 || true
elif [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 || true
fi
