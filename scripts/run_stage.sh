#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash scripts/run_stage.sh {ResNet18|DeiT-Tiny|Swin-T} [full|half]' >&2
  exit 2
fi
MODEL="$1"
BUDGET="${2:-full}"
case "$MODEL" in ResNet18|DeiT-Tiny|Swin-T) ;; *) echo 'Unknown model' >&2; exit 2;; esac
case "$BUDGET" in full|half) ;; *) echo 'Unknown budget' >&2; exit 2;; esac
PY="${DERMA_PYTHON:-$PWD/.conda-ubuntu/bin/python}"
"$PY" -u run_main.py train --model "$MODEL" --budget "$BUDGET"
# The child has actually exited before its PID is checked here.
"$PY" run_main.py verify-stage --model "$MODEL" --budget "$BUDGET" --mark-exited
echo 'This model stage has finished and exited. No next model was started.'
