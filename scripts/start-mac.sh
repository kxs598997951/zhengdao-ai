#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
# pipefail preserves the actual failure status rather than tee's status.
(
  set -euo pipefail
  case "$(uname -s)/$(uname -m)" in
    Darwin/arm64)
      target=aarch64-apple-darwin
      sha=dc3bee4abbb3bac267a3985a23ea7617d19d41ff381dbaf560ba415ad65af68f ;;
    Linux/x86_64)
      target=x86_64-unknown-linux-gnu
      sha=c2def3db178ade63933fa15ffc96e882c196ce53e06173dcee05b36c5f6f68f5 ;;
    *) echo "This installer supports Apple Silicon macOS and Linux x64."; exit 1 ;;
  esac
  if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize("P")==8; import pip'; then
    mv .venv ".venv-backup-$(date +%Y%m%d-%H%M%S)"
  fi
  if [ ! -x .venv/bin/python ]; then
    if [ -e .venv ]; then mv .venv ".venv-backup-$(date +%Y%m%d-%H%M%S)"; fi
    echo "Preparing local Python 3.12..."
    mkdir -p .bootstrap
    archive=".bootstrap/uv-0.9.18-$target.tar.gz"
    verify() { [ -f "$archive" ] && [ "$(shasum -a 256 "$archive" | awk '{print $1}')" = "$sha" ]; }
    if ! verify; then
      curl --fail --location --retry 3 --output "$archive.part" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-$target.tar.gz"
      [ "$(shasum -a 256 "$archive.part" | awk '{print $1}')" = "$sha" ] || { echo "uv archive checksum mismatch"; exit 1; }
      mv "$archive.part" "$archive"
    fi
    stage="$(mktemp -d .bootstrap/extract-XXXXXX)"
    trap 'rm -rf "$stage"' EXIT
    tar -xzf "$archive" -C "$stage"
    cp "$stage/uv-$target/uv" .bootstrap/uv
    export UV_PYTHON_INSTALL_DIR="$PWD/.bootstrap/python" UV_CACHE_DIR="$PWD/.bootstrap/uv-cache"
    .bootstrap/uv venv --seed --python 3.12 --managed-python .venv
  fi
  # Legacy flags route to the same installation path.
  while [ "${1:-}" = --quality ] || [ "${1:-}" = --full ]; do shift; done
  export PYTHONUTF8=1 PYTHONUNBUFFERED=1
  .venv/bin/python scripts/bootstrap.py "$@"
) 2>&1 | tee -a logs/startup-mac.log
