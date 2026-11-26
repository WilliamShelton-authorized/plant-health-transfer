#!/bin/bash
#SBATCH --job-name=dda4220_download
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=logs/download-only-%j.out
#SBATCH --error=logs/download-only-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash scripts/download.sh
