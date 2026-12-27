#!/usr/bin/env bash
# Repeats a resumable command in time-limited chunks until it exits with something other than 3.
set -uo pipefail
while true; do
  "$(dirname "$0")/queue.sh" "$@"
  code=$?
  [[ $code -eq 3 ]] || exit $code
done
