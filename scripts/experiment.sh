#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" -m plant_health.datasets.download
"$PYTHON" -m plant_health.datasets.extract --workers "$CPU_WORKERS"
"$PYTHON" -m plant_health.experiments.batch
