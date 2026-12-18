# Random-label MNIST · 70-epoch replication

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
The ordering in [Figure 2](https://arxiv.org/pdf/2411.04034) remains unreproduced.
Soft Reset was stable across task blocks, while L2 Init's lead over Hard Reset
shrank from 9.86 to 1.90 points. The next comparison should vary retention
learning rate and prior scale separately with these same seeds and data.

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
