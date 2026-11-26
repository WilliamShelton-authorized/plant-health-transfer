#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=none
"$PYTHON" -m plant_health.datasets.download "$@"
