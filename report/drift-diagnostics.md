# Stationary and single-drift diagnostics

Slurm array 1165292 in ~/phase1-adam-drift-1218. Submit with
`sbatch scripts/drift.slurm` after creating logs/ and providing .venv and data/MNIST.
Use a fresh results directory for each submission. This is a seed 3 screen, separate
from the 200-task reproduction. The [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=35)
reports that code could not be released. No independent implementation was identified
in GitHub README searches for the title or arXiv identifier.

Each pair uses identical initialization, images, fixed crops and shuffle schedule.
Ten blocks of 70 epochs each give 55,300 updates. Even array indices keep random
labels A throughout. Odd indices switch to independent labels B at update 27,651
(one-based). Some labels coincide by chance. No boundary signal reaches the optimizer.

| Indices | Policy |
|---|---|
| 0–1 | Standard Soft Reset |
| 2–3 | SGD |
| 4–5 | Estimate retention but apply one |
| 6–7 | Zero prior noise |
| 8–9, 10–11, 12–13 | Average 4, 8, 16 independent loss gradients before projection |

Use results/diagnostics/drift/<mode>-<policy>-3/meta.json for tensor order and config.
Files 00.npz through 09.npz hold one block each. grad has axes batch, draw, tensor.
Reconstruct proposed gamma as clip(1 - 0.1 * grad.mean(axis=1), 0, 1).
gamma records applied retention. SGD has neither field. size, accuracy and loss_before
are per batch before learning. loss_after_reset precedes SGD. distance_end is per-tensor
Euclidean distance from initialization after each block.

Check that SGD and frozen agree and that paired runs agree through block 04.
Compare late stationary accuracy, signed gradient mean and variance, positive gradient
frequency, mean applied shrinkage and reset loss change. Separate 16-example tails.
Compare the first 32 steps and first epoch of block 05 to the stationary counterpart
and track recovery through block 09. Frequent shrinkage alone cannot establish harm.
Look for better stationary accuracy with fewer draws of extreme gradients while
preserving recovery after drift. Confirm promising contrasts across seeds.
