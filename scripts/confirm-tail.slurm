#!/bin/bash
#SBATCH --job-name=tail-check
#SBATCH --partition=P100,3090
#SBATCH --array=0-7%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Follow-up to the original seed 3 probe. Leave the 200-task files untouched.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
id=${SLURM_ARRAY_TASK_ID:?}
((id >= 0 && id < 8)) || exit 2
if ((id < 2)); then
  policies=(soft hard)
  exec .venv/bin/python -u scripts/probe_resets.py scaled "${policies[id]}" \
    --tasks 20 --seed 3 --device cuda
fi
methods=(soft-reset hard-reset)
seed=$(((id - 2) / 2))
method=${methods[id % 2]}
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist "$method" \
  --init lecun --tasks 20 --epochs 70 --drop-last --seed "$seed" --device cuda \
  --output "results/diagnostics/confirm-drop/$method-$seed.json"
