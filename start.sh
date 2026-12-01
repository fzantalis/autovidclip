#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Python 3.10+ is required. Install it from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment..."
  "$PYTHON_BIN" -m venv .venv
fi

if [ ! -f ".venv/.installed" ]; then
  echo "Installing dependencies (first run takes a few minutes)..."
  .venv/bin/python -m pip install --upgrade pip
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected. Installing PyTorch with CUDA support..."
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  fi
  .venv/bin/python -m pip install -r requirements.txt
  echo "ok" > .venv/.installed
fi

echo ""
echo "Starting AutoVidClip at http://127.0.0.1:8000"
echo "First launch downloads the local Laya model (~800 MB) once."
echo "Press Ctrl+C to stop."
echo ""

(
  sleep 4
  if command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:8000"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:8000" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/python app.py
