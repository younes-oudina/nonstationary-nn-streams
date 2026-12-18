#!/bin/bash
#SBATCH --job-name=freq
#SBATCH --partition=P100
#SBATCH --array=0-11%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1
policies=(base every10 every50 every100 window4 window8)
modes=(stationary single)
i=${SLURM_ARRAY_TASK_ID:?}
exec .venv/bin/python -u scripts/probe_frequency.py "${modes[i%2]}" "${policies[i/2]}" --seed 3
