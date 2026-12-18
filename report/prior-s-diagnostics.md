# Random-label MNIST · Prior sampling and s

On 16 December 2026, Slurm array `1160916` was submitted from
`~/phase1-adam-prior-s` on Télécom Paris. The code is based on `3bd6383` with
the local sampler and runner changes. CPU job `1160914` passed all 111 tests,
including prior scale, truncation, zero bias noise and random generator replay.
The earlier 200-task runs are in a different directory.

## Design

Each run uses seed 3, 50 tasks of 70 epochs (5,530 batches per task), batch size
128, fixed crops and uniform random labels. All models start with the same LeCun
initialization. The SGD learning rate, retention learning rate and p are each 0.1.
Only the noise used to estimate retention and the posterior scale s vary.

| s | LeCun array index | Gaussian array index |
|---|---:|---:|
| 0.6 | 0 | 1 |
| 0.8 | 2 | 3 |
| 0.9 | 4 | 5 |
| 1.0 | 6 | 7 |

The Gaussian control uses standard deviation 0.1/√256 for every tensor. LeCun
draws use a variance-corrected truncated normal with standard deviation
0.1/√fan-in for weights and zero noise on biases. Both are then multiplied by
√(1 − γ² + γ²s²). At s = 1 the learning rate stays constant, but interpolation
toward the initial parameters remains active.

## Reproduction and analysis

With the environment and MNIST data available, run `mkdir -p logs` and
`sbatch scripts/prior-s.slurm` from the project root. The [launcher](../scripts/prior-s.slurm)
limits the array to two concurrent GPUs. Inspect `sacct -X -j 1160916` and
`logs/prior-s-1160916_*.out`. JSON results and checkpoints live under
`results/diagnostics/prior-s/`, outside the tracked 200-task results.
Resume only an interrupted index with `sbatch --array=INDEX scripts/prior-s.slurm`,
substituting its integer index.

Compare samplers at equal s and compare each s with 0.6 within sampler. Rank by
cumulative online error over all 50 tasks and report tasks 1–10 and 41–50
separately to check for declines. Seed 3 is a screening seed. Confirm any
improvement over 200 tasks on seeds 0–2 before drawing conclusions.

## Results · 17 December 2026

All eight runs completed successfully. SHA-256 checksums matched the cluster
copies. Each run contained 50 consecutive task records. The table is ordered
by cumulative error, lowest first. Accuracy values are percentages.

| Prior | s | All 50 | First 10 | Last 10 | Cumulative error |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.6 | 48.34 | 46.11 | 48.84 | 142840.54 |
| Gaussian | 0.8 | 47.97 | 46.34 | 48.87 | 143850.26 |
| Gaussian | 0.9 | 47.43 | 47.28 | 47.80 | 145353.23 |
| Gaussian | 1.0 | 45.38 | 44.36 | 47.10 | 151029.02 |
| LeCun | 0.6 | 44.53 | 41.67 | 45.30 | 153380.92 |
| LeCun | 0.8 | 41.46 | 41.31 | 41.27 | 161869.30 |
| LeCun | 1.0 | 40.11 | 39.03 | 39.11 | 165592.00 |
| LeCun | 0.9 | 39.95 | 41.09 | 39.12 | 166030.09 |

On seed 3, the Gaussian prior led by 3.81–7.48 percentage points at matched
s. The original Gaussian setting (s = 0.6) led s = 0.8 by just 0.37 points.
A single seed cannot establish a reliable difference between these two settings.
All runs used LeCun network initialization. None of the alternatives improved
the primary metric enough to warrant promotion to a full run. Raw files are
stored locally under `results/diagnostics/prior-s/`, which Git ignores.
