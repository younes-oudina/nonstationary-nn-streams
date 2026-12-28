# Random-label MNIST · 70-epoch replication

[Single-backward extension and 200-task comparison](oneback20.md) uses seeds 1–3. The original sweep below uses seeds 0–2.

**200-task finding.** One retention update at ηγ = 0.015 achieved 67.82% mean
online accuracy, compared with 64.89% for five updates at 0.003 and 53.90%
for Hard Reset. [See the Figure 2 comparison](#single-step-confirmation).

## Single-step confirmation

![Online accuracy for one and five retention updates versus matched Hard Reset](../results/figures/phase1/gamma1-comparison.png)

[Vector figure](../results/figures/phase1/gamma1-comparison.pdf) · [Figure 2, center panel, page 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=8)

Each line averages the unsmoothed per-task online accuracy of seeds 0–2.
Bands show ±1 sample SD across seeds. Dashed lines are approximate visual
readings of the paper's typical levels, not digitized observations.
The original panel places Soft Reset around 60% and Hard Reset around 46%.
We recover the ordering and a similar gap (+13.92 percentage points), but
both absolute levels are higher. Our one-step trajectory also rises over
the first few dozen tasks, whereas the paper's Soft Reset stays near 60%.
This is a qualitative replication of the random-label MNIST comparison.

### Matched 200-task results

Values are percentages. SD describes variation across the three seed means.
Δ is the mean paired difference from Hard Reset in percentage points.

<!-- long1 -->
| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | 1–100 | 101–200 | Δ vs Hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard Reset | 54.47 | 53.90 | 53.33 | 53.90 ± 0.57 | 53.96 | 53.84 | +0.00 |
| K=1 · ηγ=0.015 | 70.00 | 66.61 | 66.85 | 67.82 ± 1.89 | 66.49 | 69.14 | +13.92 |
| K=1 · ηγ=0.014 | 66.23 | 64.66 | 65.68 | 65.52 ± 0.79 | 63.81 | 67.23 | +11.62 |
| K=5 · ηγ=0.003 | 68.28 | 66.35 | 60.05 | 64.89 ± 4.31 | 61.19 | 68.59 | +10.99 |
| K=5 · ηγ=0.005 | 51.92 | 53.00 | 54.80 | 53.24 ± 1.45 | 54.20 | 52.28 | -0.66 |
<!-- /long1 -->

At 0.015, one update beat Hard Reset on 196, 182 and 188 of 200 tasks
for seeds 0, 1 and 2. Excluding the 20 tasks used for screening, the
respective margins were +16.59, +13.51 and +14.52 points. The last 50
tasks averaged 69.26% against 53.90%. At 0.014 the corresponding last-50
mean was 68.14%, with 191, 174 and 192 wins across the full streams.

One update at 0.015 exceeded five at 0.003 by 2.93 points on average.
Their nominal products K × ηγ coincide, but repeated gradient evaluations
can change the update. These runs do not establish equivalence or isolate
the effect of K. We reused the screening seeds, so the longer runs test
persistence on those streams. Independent-seed validation remains open.

### Single-step screening over 20 tasks

The first column gives ηγ. The reference is the first 20 tasks of the
matched 200-task Hard Reset runs. All runs used fixed 24×24 crops, 70
epochs per task, LeCun initialization, p = 0.1, s = 0.6 and SGD rate 0.1.

<!-- short1 -->
| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | 1–10 | 11–20 | Δ vs Hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 49.82 | 48.66 | 53.75 | 50.74 ± 2.67 | 62.67 | 38.82 | -3.34 |
| 0.012 | 56.34 | 58.49 | 55.18 | 56.67 ± 1.68 | 61.71 | 51.63 | +2.59 |
| 0.014 | 58.47 | 57.15 | 57.74 | 57.79 ± 0.66 | 59.81 | 55.76 | +3.70 |
| 0.015 | 60.35 | 59.63 | 56.62 | 58.87 ± 1.98 | 60.12 | 57.62 | +4.78 |
| 0.016 | 58.16 | 58.10 | 56.38 | 57.55 ± 1.01 | 59.69 | 55.40 | +3.46 |
| 0.018 | 57.09 | 56.00 | 55.16 | 56.08 ± 0.97 | 58.16 | 54.00 | +2.00 |
| 0.020 | 55.61 | 56.33 | 56.38 | 56.11 ± 0.43 | 58.14 | 54.07 | +2.02 |
| 0.022 | 56.70 | 58.46 | 56.65 | 57.27 ± 1.03 | 58.49 | 56.05 | +3.19 |
| 0.025 | 49.56 | 57.49 | 57.92 | 54.99 ± 4.71 | 56.41 | 53.57 | +0.90 |
| 0.030 | 51.67 | 51.55 | 56.14 | 53.12 ± 2.61 | 54.97 | 51.27 | -0.97 |
| 0.040 | 52.24 | 52.15 | 50.74 | 51.71 ± 0.84 | 53.93 | 49.49 | -2.38 |
| 0.050 | 52.05 | 52.08 | 50.76 | 51.63 ± 0.75 | 52.54 | 50.71 | -2.46 |
<!-- /short1 -->

Slurm array 1186002 ran the [36 screening jobs](../scripts/gamma1fine.slurm)
([JSON](../results/phase1/gamma/gamma1fine/)). Array 1186691 completed
the [six confirmation jobs](../scripts/gamma1confirm.slurm)
([JSON](../results/phase1/gamma/gamma1confirm/)). Copy each output folder
from `results/diagnostics/` to `results/phase1/gamma/` and run
`python scripts/plot_gamma1.py` with NumPy and Matplotlib to rebuild this
figure and both tables. Both scripts explicitly request one step. The
runner omits gamma_steps when it equals the Soft Reset default of one.

## Initial replication

On 16 December 2026 we submitted Slurm array `1159810` on Télécom Paris from revision
`3bd638391f25bfa1400452bba24fb59acde0260d`. All 108 tests passed in job `1159807`.
The cluster uses PyTorch 2.5.1+cu118. The launch script is [mnist70.slurm](../scripts/mnist70.slurm).

## Protocol

We use 200 tasks of 70 epochs each (5,530 batches per task), LeCun initialization,
fixed 24 × 24 crops, batch size 128 and SGD learning rate 0.1. The 70-epoch
duration follows our reading of Figure 4. LeCun initialization is an assumption.
Both changed relative to the archived 400-epoch runs, so a change in performance
cannot be attributed to duration alone.

| Array indices for seeds 0, 1, 2 | Method | Additional parameters |
|---|---|---|
| 0, 4, 8 | Soft Reset | s = 0.6, retention learning rate = 0.1, p = 0.1 |
| 1, 5, 9 | Hard Reset | Same initial weights at each boundary |
| 2, 6, 10 | Online SGD | No resets |
| 3, 7, 11 | L2 Init | λ = 0.001 |

## Monitoring and recovery

On the GPU gateway, use the following commands.

```bash
cd ~/phase1-adam-3bd6383
squeue -j 1159810
sacct -X -j 1159810 --format=JobID,State,Elapsed,ExitCode
tail -n 3 logs/mnist70-1159810_*.out
```

The array allows three GPUs simultaneously. Each index has a ten-hour limit.
For a failed or timed-out index, first verify it has stopped and inspect its log.
For example, to resume index 4 only, use `sbatch --array=4 scripts/mnist70.slurm`
from the same directory. Checkpoints are written after each task.

## Analysis plan

Collect the JSON files from `results/phase1/random_label_mnist-lecun/`.
Require all 12 method–seed combinations, complete status, 200 consecutive tasks
and finite online accuracies before reporting final averages. Compute mean
accuracy per seed over all tasks and separately over the last 50. Report
mean and sample standard deviation across seeds and the paired Soft Reset
minus Hard Reset difference for each seed. Compare the curves with Figure 2
and retain the original 400-epoch series as a separate protocol.

## Results for array 1159810

All 12 jobs exited successfully. Each [saved run](../results/phase1/random_label_mnist-lecun/)
contains 200 consecutive tasks with valid accuracies. All local SHA-256 checksums
match the files on the cluster. Values are online accuracy in percent, averaged
over seeds 0–2. The ± values give the sample standard deviation of seed means.

| Method | All tasks | First 50 | 51–100 | 101–150 | Last 50 |
|---|---:|---:|---:|---:|---:|
| Online SGD | 11.13 ± 0.03 | 13.58 | 10.30 | 10.31 | 10.33 |
| Hard Reset | 53.90 ± 0.57 | 54.01 | 53.91 | 53.78 | 53.90 |
| L2 Init | 60.28 ± 0.87 | 63.87 | 62.36 | 59.11 | 55.80 |
| Soft Reset | 47.53 ± 3.04 | 47.52 | 47.63 | 47.33 | 47.66 |

For the last 50 tasks, Soft Reset minus Hard Reset was −5.98, −4.10 and
−8.64 percentage points for seeds 0, 1 and 2, respectively (mean −6.24).
The ordering in [Figure 2](https://arxiv.org/pdf/2411.04034) was absent at the initial settings.
Soft Reset was stable across task blocks, while L2 Init's lead over Hard Reset
shrank from 9.86 to 1.90 points. The subsequent sweeps revisit the retention learning rate.

## Soft Reset sensitivity study · Slurm array 1160842

The [launcher](../scripts/mnist70-sweep.slurm) uses the same code, LeCun initialization,
200 tasks, 70 epochs per task and seeds 0–2 as array 1159810. Each run changes
one setting from the baseline (retention learning rate 0.1, prior scale p = 0.1).
Up to three jobs run concurrently. Output folders are relative to `results/phase1/`.

| Indices for seeds 0, 1, 2 | Retention learning rate | p | Folder |
|---|---:|---:|---|
| 0, 2, 4 | 0.01 | 0.1 | `random_label_mnist-lecun-eta0.01/` |
| 1, 3, 5 | 0.1 | 0.05 | `random_label_mnist-lecun-p0.05/` |

Compare each variant with the original Soft Reset and Hard Reset runs using
paired seed differences over all 200 tasks and separately over the last 50.
Report both variants. These comparisons use the same seeds that informed
the parameter choices and are exploratory.

On the gateway, use `sacct -X -j 1160842 --format=JobID,State,Elapsed,ExitCode`
to check progress. From `~/phase1-adam-3bd6383`, inspect `logs/mnist70-sweep-1160842_*.out`.
For a stopped, incomplete index, use the same recovery procedure as above
with `scripts/mnist70-sweep.slurm`.

## Sensitivity results · 17 December 2026

All six jobs in array 1160842 completed. Each file contained 200 consecutive
tasks and matched its cluster SHA-256 checksum. Accuracy is in percent. The
spread is the sample standard deviation over three seed means.

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Last 50 |
|---|---:|---:|---:|---:|---:|
| Hard Reset | 54.47 | 53.90 | 53.33 | 53.90 ± 0.57 | 53.90 |
| Original Soft Reset | 48.80 | 49.73 | 44.07 | 47.53 ± 3.04 | 47.66 |
| Retention rate 0.01 | 44.75 | 38.79 | 41.76 | 41.77 ± 2.98 | 41.23 |
| Prior scale 0.05 | 39.75 | 40.94 | 37.75 | 39.48 ± 1.61 | 40.04 |

Both changes reduced full-run accuracy on all three seeds. Relative to the
original Soft Reset, the mean losses were 5.77 and 8.06 percentage points,
respectively, computed before rounding. The early gain at the lower retention
rate did not persist. See also the [separate seed 3 diagnostics](prior-s-diagnostics.md).

## Retention-step sweeps and 200-task confirmation

![Task accuracy and paired differences](../results/figures/phase1/gamma-comparison.png)

[Vector figure](../results/figures/phase1/gamma-comparison.pdf) · [Raw scores](../results/phase1/gamma/)

Lines show the unsmoothed mean of three seeds per task. Shading spans one
sample standard deviation. The right panel subtracts Hard Reset within each
seed before averaging. All scores are percentages. Δ is in percentage points.
Each task averages pre-update accuracy over 5,530 minibatches.

### Full 200-task comparison

<!-- confirmation -->
| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | 1–100 | 101–200 | Δ vs Hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online SGD | 11.16 | 11.14 | 11.09 | 11.13 ± 0.03 | 11.94 | 10.32 | -42.77 |
| Hard Reset | 54.47 | 53.90 | 53.33 | 53.90 ± 0.57 | 53.96 | 53.84 | +0.00 |
| L2 Init | 60.99 | 59.30 | 60.55 | 60.28 ± 0.87 | 63.11 | 57.45 | +6.38 |
| Soft Reset · K=1 | 48.80 | 49.73 | 44.07 | 47.53 ± 3.04 | 47.57 | 47.50 | -6.37 |
| K=5 · ηγ=0.003 | 68.28 | 66.35 | 60.05 | 64.89 ± 4.31 | 61.19 | 68.59 | +10.99 |
| K=5 · ηγ=0.005 | 51.92 | 53.00 | 54.80 | 53.24 ± 1.45 | 54.20 | 52.28 | -0.66 |
<!-- /confirmation -->

### Five- and ten-step screening results

![Three-seed means for all retention settings](../results/figures/phase1/gamma-sweep.png)

[Vector sweep figure](../results/figures/phase1/gamma-sweep.pdf)

The comparison uses tasks 1–20 of the archived Hard Reset runs (54.09%).
The separate [crop campaign](crop20.md) gave 54.07% for this protocol.
The sweep figure shows seed means. The table gives between-seed variation.

<!-- sweep -->
| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | 1–10 | 11–20 | Δ vs Hard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard Reset | 54.40 | 54.19 | 53.68 | 54.09 ± 0.37 | 54.13 | 54.05 | +0.00 |
| K=5 · ηγ=0.001 | 29.10 | 29.70 | 31.58 | 30.12 ± 1.30 | 44.27 | 15.97 | -23.96 |
| K=5 · ηγ=0.002 | 43.38 | 46.81 | 47.26 | 45.82 ± 2.13 | 59.61 | 32.02 | -8.27 |
| K=5 · ηγ=0.003 | 58.84 | 60.83 | 55.30 | 58.32 ± 2.80 | 59.12 | 57.53 | +4.24 |
| K=5 · ηγ=0.005 | 57.23 | 57.78 | 56.78 | 57.26 ± 0.50 | 58.50 | 56.02 | +3.18 |
| K=5 · ηγ=0.007 | 51.92 | 52.13 | 51.34 | 51.80 ± 0.41 | 53.86 | 49.73 | -2.29 |
| K=5 · ηγ=0.01 | 52.19 | 52.80 | 50.85 | 51.95 ± 1.00 | 53.27 | 50.62 | -2.14 |
| K=5 · ηγ=0.1 | 34.43 | 34.04 | 33.41 | 33.96 ± 0.51 | 33.42 | 34.50 | -20.13 |
| K=10 · ηγ=0.001 | 50.82 | 47.37 | 59.78 | 52.66 ± 6.41 | 62.75 | 42.56 | -1.43 |
| K=10 · ηγ=0.002 | 56.76 | 55.64 | 58.23 | 56.88 ± 1.30 | 59.76 | 53.99 | +2.79 |
| K=10 · ηγ=0.003 | 52.01 | 51.86 | 56.19 | 53.35 ± 2.46 | 55.42 | 51.29 | -0.73 |
| K=10 · ηγ=0.005 | 51.95 | 52.10 | 51.19 | 51.75 ± 0.49 | 53.44 | 50.05 | -2.34 |
| K=10 · ηγ=0.007 | 53.69 | 52.11 | 49.25 | 51.68 ± 2.25 | 52.19 | 51.18 | -2.40 |
| K=10 · ηγ=0.01 | 51.19 | 51.06 | 46.52 | 49.59 ± 2.66 | 49.17 | 50.01 | -4.50 |
| K=10 · ηγ=0.1 | 29.25 | 28.33 | 29.00 | 28.86 ± 0.48 | 28.71 | 29.01 | -25.23 |
<!-- /sweep -->

### Interpretation and reproducibility

Five retention steps at 0.003 improved on Hard Reset by 13.81, 12.45 and
6.71 percentage points for seeds 0–2 over 200 tasks. The advantage grew to
14.75 points on average over tasks 101–200. The alternative rate 0.005
led after 20 tasks but fell 0.66 points behind over 200. At ten steps,
0.002 won the short comparison but lost its mean advantage on tasks 11–20.

The five-step variant recovered the direction of the Soft Reset advantage
in [Figure 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=8).
The initial one-step setting trailed Hard Reset. The [single-step confirmation](#single-step-confirmation) above recovers the advantage after tuning ηγ.

The campaigns used revision dec2520, the fixed-crop protocol above, s = 0.6,
p = 0.1 and SGD rate 0.1. All 48 runs finished. The two 20-task arrays
crossed K = 5 and 10 with seven rates in total. The confirmation repeated
the two selected settings from initialization with a 200-task horizon.

| Slurm array | Runs | Script | Archived JSON |
|---|---:|---|---|
| 1179976 | 18 | [Initial sweep](../scripts/gamma-sweep.slurm) | [coarse](../results/phase1/gamma/coarse/) |
| 1183528 | 24 | [Finer sweep](../scripts/gamma-fine.slurm) | [fine](../results/phase1/gamma/fine/) |
| 1184251 | 6 | [Confirmation](../scripts/gamma200.slurm) | [confirmation](../results/phase1/gamma/confirmation/) |

Run `python scripts/plot_gamma.py` from the repository root with NumPy and
Matplotlib to regenerate the tables and both figures. Slurm output directories
gamma20, gammafine and gamma200 map to the three archive folders in order.
