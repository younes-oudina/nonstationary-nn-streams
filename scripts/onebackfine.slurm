#!/bin/bash
#SBATCH --job-name=onebackfine
#SBATCH --partition=P100,3090
#SBATCH --array=0-7%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
rates=(0.012 0.013 0.014 0.016 0.017 0.018 0.020 0.022)
time .venv/bin/python -u scripts/oneback20.py --seed 0 --eta "${rates[i]}"
