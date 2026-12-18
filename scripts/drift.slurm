#!/bin/bash
#SBATCH --job-name=drift
#SBATCH --partition=P100,3090
#SBATCH --array=0-13%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
policies=(soft sgd frozen no-noise mc4 mc8 mc16)
modes=(stationary single)
i=${SLURM_ARRAY_TASK_ID:?}
exec .venv/bin/python -u scripts/probe_drift.py "${modes[i%2]}" "${policies[i/2]}" --seed 3
