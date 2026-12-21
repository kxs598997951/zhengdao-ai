#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs .bootstrap/temp .bootstrap/cache/pip .bootstrap/python .bootstrap/uv-cache
# Keep the original terminal for native progress renderers even while tee logs stdout.
exec 3>&1 4>&2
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
  export TEMP="$PWD/.bootstrap/temp" TMP="$PWD/.bootstrap/temp" TMPDIR="$PWD/.bootstrap/temp"
  export PIP_CACHE_DIR="$PWD/.bootstrap/cache/pip"
  export UV_PYTHON_INSTALL_DIR="$PWD/.bootstrap/python" UV_CACHE_DIR="$PWD/.bootstrap/uv-cache"
  export UV_HTTP_TIMEOUT=30 UV_HTTP_RETRIES=3 UV_CONCURRENT_DOWNLOADS=1
  unset UV_NO_PROGRESS
  echo "Project cache/temp: $PWD/.bootstrap"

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
          origin="https://github.com/astral-sh/uv/releases/download/0.9.18/uv-$target.tar.gz"
          mirror="https://mirrors.ustc.edu.cn/github-release/astral-sh/uv/0.9.18/uv-$target.tar.gz"
          verified=0
          for i in 0 1 2 3 4 5; do
            if [ -f "$archive.part" ] && [ "$(shasum -a 256 "$archive.part" | awk '{print $1}')" = "$sha" ]; then verified=1; break; fi
            source="$origin"
            proxy_args=()
            if [ "${ZHENGDAO_OFFICIAL_ONLY:-}" != 1 ] && [ $((i%2)) -eq 0 ]; then
              source="$mirror"; proxy_args=(--noproxy mirrors.ustc.edu.cn)
            fi
            echo "Downloading uv ($((i+1))/6): $source"
            if curl --fail --location --progress-bar --connect-timeout 20 --speed-limit 1024 --speed-time 30 --continue-at - "${proxy_args[@]+"${proxy_args[@]}"}" --output "$archive.part" "$source" 2>&4; then
              if [ "$(shasum -a 256 "$archive.part" | awk '{print $1}')" = "$sha" ]; then verified=1; break; fi
              rm -f "$archive.part"
            else
              result=$?
              if [ "$result" -eq 33 ] && [ "$i" -ge 1 ]; then rm -f "$archive.part"; fi
            fi
            echo "uv download incomplete; switching source/retrying."
            sleep 2
          done
          [ "$verified" -eq 1 ] || { echo "uv archive download/checksum failed; existing data preserved."; exit 1; }
          mv "$archive.part" "$archive"
        fi
        stage="$(mktemp -d .bootstrap/extract-XXXXXX)"
        trap 'rm -rf "$stage"' EXIT
        tar -xzf "$archive" -C "$stage"
        cp "$stage/uv-$target/uv" .bootstrap/uv
        uv="$PWD/.bootstrap/uv"
      fi
      export UV_PYTHON_INSTALL_DIR="$PWD/.bootstrap/python" UV_CACHE_DIR="$PWD/.bootstrap/uv-cache"
      python_ready=0
      for i in 0 1 2 3; do
        if [ "${ZHENGDAO_OFFICIAL_ONLY:-}" != 1 ] && [ $((i%2)) -eq 0 ]; then
          export UV_PYTHON_INSTALL_MIRROR="https://mirrors.ustc.edu.cn/github-release/astral-sh/python-build-standalone/"
        else unset UV_PYTHON_INSTALL_MIRROR; fi
        echo "Preparing Python 3.12 ($((i+1))/4); download progress follows."
        if "$uv" python install 3.12 --no-bin >&3 2>&4; then python_ready=1; break; fi
        sleep 2
      done
      [ "$python_ready" -eq 1 ] || { echo "Python download failed after retries; project data preserved."; exit 1; }
      for i in 0 1 2 3; do
        index="https://pypi.org/simple"
        if [ "${ZHENGDAO_OFFICIAL_ONLY:-}" != 1 ] && [ $((i%2)) -eq 0 ]; then
          index="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
        fi
        echo "Preparing project pip ($((i+1))/4): $index"
        if "$uv" venv --seed --python 3.12 --managed-python --index-url "$index" .venv >&3 2>&4 && project_ready; then ready=1; break; fi
        backup_venv
        sleep 2
      done
      [ "$ready" -eq 1 ] || { echo "Python environment preparation failed."; exit 1; }
    fi
  fi
  while [ "${1:-}" = --quality ] || [ "${1:-}" = --full ]; do shift; done
  .venv/bin/python scripts/bootstrap.py "$@"
) 2>&1 | tee -a logs/startup-mac.log
