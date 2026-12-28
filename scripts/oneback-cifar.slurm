#!/bin/bash
#SBATCH --job-name=cifar-ob
#SBATCH --partition=P100,3090
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Prepare data once before submission and create logs/ in the repository root.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
time .venv/bin/python -u scripts/oneback20.py --dataset cifar10 --tasks 200 --seed "$i" --eta 0.014
