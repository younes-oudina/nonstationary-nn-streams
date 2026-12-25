#!/bin/bash
#SBATCH --job-name=gamma200
#SBATCH --partition=P100,3090
#SBATCH --array=0-5%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
rates=(0.003 0.005)
k=5
eta=${rates[i%2]}
seed=$((i/2))
echo "K=$k eta=$eta seed=$seed"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
 --gamma-steps "$k" --retention-lr "$eta" --seed "$seed" --tasks 200 --epochs 70 \
 --init lecun --p 0.1 --s 0.6 --lr 0.1 --device cuda \
 --output "results/diagnostics/gamma200/k$k-eta$eta-seed$seed.json"
