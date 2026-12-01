#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================"
echo "  AutoVidClip Local Launcher"
echo "============================================"
echo ""

echo "[1/4] Checking Python..."
PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "ERROR: Python 3.10+ is required. Install from https://www.python.org/downloads/"
  exit 1
fi
"$PYTHON_BIN" --version

echo ""
echo "[2/4] Checking virtual environment..."
if [ ! -x ".venv/bin/python" ]; then
  echo "Creating .venv ..."
  "$PYTHON_BIN" -m venv .venv
fi

echo ""
echo "[3/4] Checking dependencies..."
if [ ! -f ".venv/.installed" ]; then
  echo "First-time setup: installing packages. This can take 2 to 5 minutes."
  .venv/bin/python -m pip install --upgrade pip
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected. Installing PyTorch with CUDA support..."
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || \
      echo "Note: CUDA PyTorch wheel unavailable for this Python version. Falling back to default PyTorch."
  fi
  .venv/bin/python -m pip install -r requirements.txt
  echo "ok" > .venv/.installed
else
  echo "Dependencies already installed."
fi

echo ""
echo "[4/4] Starting AutoVidClip server at http://127.0.0.1:8000"
echo "Your browser will open automatically once the model finishes loading."
echo "Press Ctrl+C to stop."
echo ""

exec .venv/bin/python app.py --open
