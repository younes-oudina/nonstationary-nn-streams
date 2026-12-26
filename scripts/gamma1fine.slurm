#!/bin/bash
#SBATCH --job-name=gamma1fine
#SBATCH --partition=P100,3090
#SBATCH --array=0-35%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
rates=(0.015 0.016 0.014 0.018 0.012 0.010 0.020 0.022 0.025 0.030 0.040 0.050)
k=1
eta=${rates[i/3]}
seed=$((i%3))
echo "K=$k eta=$eta seed=$seed"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
 --gamma-steps "$k" --retention-lr "$eta" --seed "$seed" --tasks 20 --epochs 70 \
 --init lecun --p 0.1 --s 0.6 --lr 0.1 --device cuda \
 --output "results/diagnostics/gamma1fine/k$k-eta$eta-seed$seed.json"
