#!/usr/bin/env bash
# Shared environment for the repository's shell entrypoints.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src"
export TORCH_HOME="$PWD/.cache/torch" XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$PWD/.cache/huggingface" PIP_CACHE_DIR="$PWD/.cache/pip"
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/.cache/matplotlib"
export CUDA_CACHE_PATH="$PWD/.cache/cuda" TRITON_CACHE_DIR="$PWD/.cache/triton"
export TORCH_EXTENSIONS_DIR="$PWD/.cache/torch_extensions"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON="${PYTHON:-.venv/bin/python}"
CPU_WORKERS="${CPU_WORKERS:-4}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" logs
