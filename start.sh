#!/usr/bin/env bash
# Launch FastAPI in the background, wait for it, then run Streamlit in the
# foreground. If either process stops, the container exits.
set -euo pipefail

API_PORT="${API_PORT:-8000}"
PUBLIC_PORT="${PORT:-7860}"

echo "[start] FastAPI on 127.0.0.1:${API_PORT}"

uvicorn app.main:app --host 127.0.0.1 --port "${API_PORT}" --app-dir backend &
API_PID=$!

cleanup() {
  kill "${API_PID}" 2>/dev/null || true
  kill "${ST_PID:-0}" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[start] waiting for /health ..."
ready=0
for _ in $(seq 1 60); do
  if python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('API_PORT', '8000') + '/health', timeout=2).read()" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "[start] API did not answer yet; starting Streamlit anyway"
fi

echo "[start] Streamlit on 0.0.0.0:${PUBLIC_PORT}"
streamlit run frontend/streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port "${PUBLIC_PORT}" \
  --server.headless true &
ST_PID=$!

wait "${ST_PID}"
