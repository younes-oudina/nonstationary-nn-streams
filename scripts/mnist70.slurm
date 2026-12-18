#!/bin/bash
#SBATCH --job-name=mnist70
#SBATCH --partition=P100,3090
#SBATCH --array=0-11%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Submit from the project root after creating logs/ and installing dependencies.
set -euo pipefail
export PYTHONPATH=src
export OMP_NUM_THREADS=1
methods=(soft-reset hard-reset sgd l2-init)
id=${SLURM_ARRAY_TASK_ID:?}
((id >= 0 && id < 12)) || exit 2
method=${methods[id % 4]}
seed=$((id / 4))
echo "node=$(hostname) method=$method seed=$seed"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist "$method" \
  --epochs 70 --tasks 200 --init lecun --seed "$seed" --device cuda
