#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p formal-results
exec 9>formal-results/.gpu.lock
flock -n 9 || { echo "本项目已有正式实验运行中。"; exit 1; }
exec > >(tee -a formal-results/run.log) 2>&1
export HF_HOME="$PWD/cache/huggingface"
export HF_HUB_DOWNLOAD_TIMEOUT=120
runner="${XDG_DATA_HOME:-$HOME/.local/share}/ouro-course-gpu-v1/bin/python"
"$runner" -u src/formal.py "${1:-all}"
