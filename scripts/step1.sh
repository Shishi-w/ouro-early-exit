#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec > >(tee step1.log) 2>&1
export HF_HOME="$PWD/cache/huggingface"
export PIP_CACHE_DIR="$PWD/cache/pip"
export HF_HUB_DOWNLOAD_TIMEOUT=120
runner="${XDG_DATA_HOME:-$HOME/.local/share}/ouro-course-gpu-v1/bin/python"
"$runner" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
if ! "$runner" -c 'import pyarrow.parquet' 2>/dev/null; then
    "$runner" -m pip install "pyarrow==18.1.0"
fi
"$runner" -u src/step1.py
