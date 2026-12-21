#!/bin/bash
cd "$(dirname "$0")" || exit 1
bash scripts/start-mac.sh "$@"
rc=$?
if [ "$rc" -ne 0 ]; then
  printf '\nStartup failed. See logs/startup-mac.log and logs/bootstrap.log.\nPress Enter to close.'
  read -r _ || true
fi
exit "$rc"
