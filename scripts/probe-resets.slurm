#!/bin/bash
#SBATCH --job-name=reset-probe
#SBATCH --partition=P100,3090
#SBATCH --array=0-18%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
# Run from the repository root with .venv, data/MNIST and logs/ in place.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
# Index, protocol and intervention are fixed before inspecting any results.
cases=(
  "original soft" "original tail-sgd" "drop soft"
  "original window" "original oracle" "original hard"
  "drop hard" "original constant-lr" "original sgd"
  "permute soft" "permute hard" "train soft" "train hard"
  "redraw soft" "redraw hard" "iid soft" "iid hard"
  "pytorch soft" "pytorch hard"
)
id=${SLURM_ARRAY_TASK_ID:?}
read -r protocol policy <<< "${cases[id]}"
tasks=20
# Short paired data checks are for screening only.
if ((id >= 9)); then tasks=5; fi
echo "$(hostname) $protocol $policy $tasks"
exec .venv/bin/python -u scripts/probe_resets.py "$protocol" "$policy" \
  --seed 3 --tasks "$tasks" --device cuda
