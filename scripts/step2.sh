#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec > >(tee step2.log) 2>&1
export HF_HOME="$PWD/cache/huggingface"
export HF_HUB_OFFLINE=1
runner="${XDG_DATA_HOME:-$HOME/.local/share}/ouro-course-gpu-v1/bin/python"
"$runner" -u src/step2.py
