#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Run this installer on Ubuntu, not on the Mac.' >&2
  exit 1
fi
command -v conda >/dev/null || { echo 'Install Miniconda/Miniforge for this Ubuntu CPU architecture first.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA driver/nvidia-smi unavailable. Fix the Ubuntu GPU driver first.' >&2; exit 1; }
if [[ ! -x .conda-ubuntu/bin/python ]]; then
  conda create --prefix "$PWD/.conda-ubuntu" python=3.12 pip -y
fi
PY="$PWD/.conda-ubuntu/bin/python"
# Official PyTorch previous-version installation recipe, CUDA 12.6 wheels.
"$PY" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -r requirements-ubuntu.txt
"$PY" -m pip check
"$PY" run_main.py environment --require-cuda
echo 'Environment prepared. No model training was started.'
