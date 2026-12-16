#!/usr/bin/env bash
# Starts the FastAPI backend (port 8000) and the React frontend (port 5173). Ctrl+C stops both.
set -e
cd "$(dirname "$0")"

PY=.venv/bin/python
[ -x "$PY" ] || PY=.venv/Scripts/python.exe          # Git Bash on Windows
[ -x "$PY" ] || { echo "[error] .venv not found (see README.md)"; exit 1; }
[ -f models/mobilenetv2_plantvillage.keras ] || { echo "[error] models/mobilenetv2_plantvillage.keras missing"; exit 1; }
[ -d frontend/node_modules ] || (cd frontend && npm install)
[ -f frontend/.env ] || cp frontend/.env.example frontend/.env

"$PY" -m uvicorn backend.main:app --port 8000 &
BACK=$!
(cd frontend && npm run dev) &
FRONT=$!
trap 'kill $BACK $FRONT 2>/dev/null' EXIT INT TERM

echo "Backend:  http://localhost:8000/docs  (model takes ~10 s to load)"
echo "Frontend: http://localhost:5173"
wait
