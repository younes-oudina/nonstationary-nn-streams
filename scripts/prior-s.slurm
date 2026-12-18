#!/bin/bash
#SBATCH --job-name=prior-s
#SBATCH --partition=P100,3090
#SBATCH --array=0-7%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Run from the repository root with logs/ and .venv/ in place.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1
id=${SLURM_ARRAY_TASK_ID:?}
((id >= 0 && id < 8)) || exit 2
samplers=(lecun gaussian)
scales=(0.6 0.8 0.9 1.0)
prior=${samplers[id % 2]}
s=${scales[id / 2]}
output="results/diagnostics/prior-s/$prior-s$s-seed3.json"
echo "node=$(hostname) prior=$prior s=$s output=$output"
exec .venv/bin/python -u scripts/run_phase1.py random_label_mnist soft-reset \
  --epochs 70 --tasks 50 --seed 3 --device cuda --init lecun --lr 0.1 \
  --retention-lr 0.1 --p 0.1 --prior-sampler "$prior" --s "$s" --output "$output"
