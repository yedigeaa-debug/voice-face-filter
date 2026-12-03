#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer Python 3.12 (best ONNX/InsightFace wheel compatibility on Apple Silicon)
if command -v /opt/homebrew/bin/python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="/opt/homebrew/bin/python3.12"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON_BIN="python3.11"
elif command -v python3.10 >/dev/null 2>&1; then
  PYTHON_BIN="python3.10"
else
  PYTHON_BIN="python3"
fi

echo "==> Using Python: $($PYTHON_BIN --version)"

if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment in local-gpu/.venv..."
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Upgrading pip & installing dependencies..."
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

echo "==> Cloning FasterLivePortrait & downloading ONNX weights from Hugging Face..."
python download_models.py

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "==> Created local-gpu/.env — open it and paste your FAL_KEY!"
fi

echo ""
echo "Setup complete! To run:"
echo "  cd \"$SCRIPT_DIR\""
echo "  source .venv/bin/activate"
echo "  # Add your FAL_KEY to .env first, then run:"
echo "  python app.py --character \"barack obama\""
echo ""
echo "Add --virtual-cam to send output directly to OBS Virtual Camera (Zoom/Discord/Meet)."
