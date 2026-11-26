#!/bin/bash
#SBATCH --job-name=dda4220_prepare
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/prepare-%j.out
#SBATCH --error=logs/prepare-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CPU_WORKERS="$SLURM_CPUS_PER_TASK"
bash scripts/prepare.sh
