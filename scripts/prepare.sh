#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=none
"$PYTHON" -m plant_health.datasets.extract --workers "$CPU_WORKERS"
"$PYTHON" -m plant_health.datasets.audit
"$PYTHON" -m plant_health.datasets.prepare_external
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" -m plant_health.experiments.prepare
