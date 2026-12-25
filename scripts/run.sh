#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec > >(tee run.log) 2>&1
export HF_HOME="$PWD/cache/huggingface"
export PIP_CACHE_DIR="$PWD/cache/pip"
export HF_HUB_DOWNLOAD_TIMEOUT=120
envdir="${XDG_DATA_HOME:-$HOME/.local/share}/ouro-course-gpu-v1"
runner="$envdir/bin/python"
shopt -s nullglob
candidates=()
for root in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge"; do
    candidates+=("$root"/envs/*/bin/python "$root/bin/python")
done
candidates=("$(command -v python || true)" "$(command -v python3 || true)" "${candidates[@]}" "$HOME"/.conda/envs/*/bin/python)
base=""
for candidate in "${candidates[@]}"; do
    [[ -x "$candidate" ]] || continue
    "$candidate" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)' 2>/dev/null || continue
    [[ -n "$base" ]] || base="$candidate"
    if "$candidate" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
        base="$candidate"
        break
    fi
done
if [[ -z "$base" ]]; then echo "需要 WSL Python 3.10–3.13，请先激活已有 PyTorch 环境再运行。"; exit 1; fi
echo "使用基础解释器 $base"
if [[ ! -x "$runner" ]] || ! "$runner" -m pip --version >/dev/null 2>&1; then
    bundled_pip=("$PWD"/cache/bootstrap/pip-*-py3-none-any.whl)
    if (( ${#bundled_pip[@]} == 1 )); then
        echo "正在从项目缓存离线安装 pip。"
        "$base" -m venv --without-pip "$envdir"
        PYTHONPATH="${bundled_pip[0]}" "$runner" -m pip install --no-index --no-deps --ignore-installed "${bundled_pip[0]}"
    elif ! "$base" -m venv "$envdir"; then
        echo "正在用 PyPA virtualenv 补齐项目环境中的 pip。"
        version=$("$base" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
        bootstrap="$PWD/cache/virtualenv-$version.pyz"
        mkdir -p "$PWD/cache"
        if [[ ! -s "$bootstrap" ]]; then
            "$base" -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
                "https://bootstrap.pypa.io/virtualenv/$version/virtualenv.pyz" "$bootstrap.part" || {
                    echo "下载失败。也可运行 sudo apt install python${version}-venv 后重试本脚本。"
                    exit 1
                }
            mv "$bootstrap.part" "$bootstrap"
        fi
        "$base" "$bootstrap" "$envdir"
    fi
    "$runner" -m pip --version
    # Expose the base environment after the project's own dependencies.
    "$runner" -c 'import sysconfig,sys,pathlib; pathlib.Path(sysconfig.get_path("purelib"),"course-base.pth").write_text(sys.argv[1]+"\n")' \
        "$("$base" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
fi
if ! "$runner" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
    echo "准备项目专用 CUDA PyTorch，首次下载可能较大。"
    "$runner" -m pip install --ignore-installed torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
fi
"$runner" -c 'import torch; assert torch.cuda.is_available(), "WSL CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0), flush=True)'
"$runner" -m pip install "transformers==4.54.1" "accelerate>=1,<2"
"$runner" -u src/benchmark.py
