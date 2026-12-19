#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
FULL=0
if [ "${1:-}" = "--full" ]; then FULL=1; shift; fi
"$PYTHON" -c 'import sys;assert sys.version_info >= (3,12), "需要 Python 3.12 或更高"'
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
if [ "$FULL" -eq 1 ]; then
  if [ "$(uname -s)" = Linux ] && ! .venv/bin/python -c 'import torch' >/dev/null 2>&1; then
    .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
  fi
  .venv/bin/python -m pip install -r requirements-full.txt
  .venv/bin/python scripts/prepare-full.py
elif ! .venv/bin/python -c 'import PIL,numpy,cv2' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python -m zhengdao.app serve --open "$@"
