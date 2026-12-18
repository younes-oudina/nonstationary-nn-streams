#!/bin/bash
#SBATCH --job-name=mnist70-sweep
#SBATCH --partition=P100,3090
#SBATCH --array=0-5%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Submit from the project root with logs/ and .venv/ in place.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
id=${SLURM_ARRAY_TASK_ID:?}
((id >= 0 && id < 6)) || exit 2
seed=$((id / 2))
if ((id % 2 == 0)); then
  variant=eta0.01
  args=(--retention-lr 0.01 --p 0.1)
else
  variant=p0.05
  args=(--retention-lr 0.1 --p 0.05)
fi
output="results/phase1/random_label_mnist-lecun-$variant/soft-reset-$seed.json"
echo "node=$(hostname) seed=$seed variant=$variant output=$output"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
  --epochs 70 --tasks 200 --init lecun --seed "$seed" --device cuda \
  "${args[@]}" --output "$output"
