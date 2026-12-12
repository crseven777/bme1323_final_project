#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 || "$1" != --authorize-test ]]; then
  echo 'Usage (only after all training stages finish): bash scripts/run_test.sh --authorize-test' >&2
  exit 2
fi
PY="${DERMA_PYTHON:-$PWD/.conda-ubuntu/bin/python}"
"$PY" -u run_main.py test --authorize-test
"$PY" run_main.py verify-test --mark-exited
echo 'Final evaluation has completed and its process has exited.'
