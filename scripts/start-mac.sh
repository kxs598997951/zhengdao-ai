#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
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
  export PYTHONUTF8=1 PYTHONUNBUFFERED=1
  backup_venv() {
    if [ -e .venv ]; then
      mv .venv ".venv-backup-$(date +%Y%m%d-%H%M%S)-$$-${RANDOM}"
    fi
  }
  project_ready() {
    [ -x .venv/bin/python ] || return 1
    .venv/bin/python scripts/probe-python.py --venv || return 1
    if ! .venv/bin/python -m pip --version; then
      echo "Local pip missing; trying bundled ensurepip (no network)."
      .venv/bin/python -m ensurepip --upgrade || return 1
    fi
  }
  try_python() {
    local candidate="$1"
    [ -x "$candidate" ] || return 1
    "$candidate" scripts/probe-python.py || return 1
    echo "Creating a project venv from installed Python (reuse compatible system packages; no Python download)."
    if "$candidate" -m venv --system-site-packages .venv && project_ready; then return 0; fi
    backup_venv
    return 1
  }
  if ! project_ready; then
    backup_venv
    ready=0
    # PATH, conventional package-manager installations and existing managed Python.
    candidates=()
    for name in python3.12 python3.13 python3 python; do
      candidate="$(command -v "$name" || true)"
      if [ "$(uname -s)" = Darwin ] && [ "$candidate" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then
        continue # Apple's developer-tools stub may otherwise trigger an unrelated installer.
      fi
      [ -n "$candidate" ] && candidates+=("$candidate")
    done
    for candidate in /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.13 \
        /usr/local/bin/python3.12 /usr/local/bin/python3.13 \
        /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
        /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
        .bootstrap/python/*/bin/python3.12 .bootstrap/python/*/bin/python3.13 \
        "$HOME"/.local/share/uv/python/*/bin/python3.12 "$HOME"/.local/share/uv/python/*/bin/python3.13; do
      [ -x "$candidate" ] && candidates+=("$candidate")
    done
    # Repeated aliases can appear; don't repeatedly try the same executable path.
    seen=$'\n'
    for candidate in ${candidates[@]+"${candidates[@]}"}; do
      case "$seen" in *$'\n'"$candidate"$'\n'*) continue ;; esac
      seen="$seen$candidate"$'\n'
      if try_python "$candidate"; then ready=1; break; fi
    done
    uv="$(command -v uv || true)"
    if [ "$ready" -eq 0 ] && [ -n "$uv" ]; then
      if "$uv" --version; then
        for version in 3.12 3.13; do
          candidate="$("$uv" python find --no-python-downloads "$version" 2>/dev/null || true)"
          if [ -n "$candidate" ] && try_python "$candidate"; then ready=1; break; fi
        done
      else
        uv=""
      fi
    fi
    if [ "$ready" -eq 0 ]; then
      for arg in "$@"; do
        if [ "$arg" = --offline ]; then echo "Offline: no usable local Python 3.12/3.13 was found."; exit 1; fi
      done
      echo "No compatible local Python 3.12/3.13 was found. Preparing independent Python 3.12; existing Python is not changed."
      mkdir -p .bootstrap
      if [ -z "$uv" ]; then
        archive=".bootstrap/uv-0.9.18-$target.tar.gz"
        verify() { [ -f "$archive" ] && [ "$(shasum -a 256 "$archive" | awk '{print $1}')" = "$sha" ]; }
        if ! verify; then
          curl --fail --location --retry 3 --connect-timeout 20 --output "$archive.part" "https://github.com/astral-sh/uv/releases/download/0.9.18/uv-$target.tar.gz"
          [ "$(shasum -a 256 "$archive.part" | awk '{print $1}')" = "$sha" ] || { echo "uv archive checksum mismatch"; exit 1; }
          mv "$archive.part" "$archive"
        fi
        stage="$(mktemp -d .bootstrap/extract-XXXXXX)"
        trap 'rm -rf "$stage"' EXIT
        tar -xzf "$archive" -C "$stage"
        cp "$stage/uv-$target/uv" .bootstrap/uv
        uv="$PWD/.bootstrap/uv"
      fi
      export UV_PYTHON_INSTALL_DIR="$PWD/.bootstrap/python" UV_CACHE_DIR="$PWD/.bootstrap/uv-cache"
      "$uv" venv --seed --python 3.12 --managed-python .venv
      project_ready
    fi
  fi
  while [ "${1:-}" = --quality ] || [ "${1:-}" = --full ]; do shift; done
  .venv/bin/python scripts/bootstrap.py "$@"
) 2>&1 | tee -a logs/startup-mac.log
