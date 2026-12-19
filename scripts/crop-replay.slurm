#!/bin/bash
#SBATCH --job-name=cropreplay
#SBATCH --partition=P100
#SBATCH --array=0-29%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
exec .venv/bin/python -u scripts/crop_replay.py "${SLURM_ARRAY_TASK_ID:?}"
