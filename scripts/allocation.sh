#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p allocation-results
exec 9>formal-results/.gpu.lock
flock -n 9 || { echo "已有 GPU 实验运行中"; exit 1; }
exec > >(tee -a allocation-results/run.log) 2>&1
export HF_HOME="$PWD/cache/huggingface"
export HF_HUB_OFFLINE=1
export PIP_CACHE_DIR="$PWD/cache/pip"
runner="${XDG_DATA_HOME:-$HOME/.local/share}/ouro-course-gpu-v1/bin/python"
"$runner" -c 'from scipy.optimize import linear_sum_assignment; from scipy.stats import spearmanr' 2>/dev/null || "$runner" -m pip install scipy==1.15.3
"$runner" -u src/allocation.py all
