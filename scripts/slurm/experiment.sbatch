#!/bin/bash
#SBATCH --job-name=dda4220_cv
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CPU_WORKERS="$SLURM_CPUS_PER_TASK"
bash scripts/experiment.sh
