#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -f models/.full-ready ]; then
  exec sh scripts/start-mac.sh
fi
sh scripts/start-mac.sh --full
