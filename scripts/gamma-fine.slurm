#!/bin/bash
#SBATCH --job-name=gammafine
#SBATCH --partition=P100,3090
#SBATCH --array=0-23%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
i=${SLURM_ARRAY_TASK_ID:?}
steps=(5 10)
rates=(0.005 0.003 0.002 0.007)
k=${steps[i%2]}
eta=${rates[i/2%4]}
seed=$((i/8))
echo "K=$k eta=$eta seed=$seed"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
 --gamma-steps "$k" --retention-lr "$eta" --seed "$seed" --tasks 20 --epochs 70 \
 --init lecun --p 0.1 --s 0.6 --lr 0.1 --device cuda \
 --output "results/diagnostics/gammafine/k$k-eta$eta-seed$seed.json"
