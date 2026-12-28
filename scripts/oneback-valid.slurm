#!/bin/bash
#SBATCH --job-name=obvalid
#SBATCH --partition=P100,3090
#SBATCH --array=0-9%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
nvidia-smi --query-gpu=name --format=csv,noheader
# Start the longer original Soft Reset control in the first wave.
if (( i == 0 )); then
  echo "Original Soft Reset K=1 eta=0.015 seed=3"
  time .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
    --gamma-steps 1 --retention-lr 0.015 --seed 3 --tasks 20 --epochs 70 \
    --init lecun --p 0.1 --s 0.6 --lr 0.1 --device cuda \
    --output "results/diagnostics/oneback20/$SLURM_ARRAY_JOB_ID/original-eta0.015-seed3.json"
else
  rates=(0.012 0.014 0.020)
  eta=${rates[(i-1)%3]}
  seed=$((1+(i-1)/3))
  echo "One-backward eta=$eta seed=$seed"
  time .venv/bin/python -u scripts/oneback20.py --seed "$seed" --eta "$eta"
fi
