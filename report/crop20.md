# Random-label MNIST preprocessing comparison

Slurm array 1166487, test job 1166485, directory ~/phase1-adam-crop20-1218.
Submit with `sbatch scripts/crop20.slurm` in a fresh checkout containing the
diagnostic scripts, .venv, data/MNIST and logs/. Use a fresh results directory.
At most four P100 jobs run concurrently. Each job runs 20 tasks. The index is
12 × seed + 3 × method index + crop index.

| Index | Method | Crop |
|---|---|---|
| 0 | Hard Reset | Random 24×24 per image, fixed across tasks |
| 1 | Online SGD | Center 24×24 |
| 2 | L2 Init | Original 28×28 |
| 3 | Soft Reset | — |

The two index columns are independent. Each method uses all three inputs and
seeds 0, 1, 2. Center cropping occurs once before batching. The intermediate
redraw setting in the loader defers cropping to prepare(), which disables batch
cropping. Uncropped inputs also change the first linear layer from 576 to 784
inputs. Only fixed random cropping follows our original interpretation of H.1.

Use 10,000 test images, independent uniform labels per task, LeCun initialization,
four 256-unit ReLU layers, SGD rate 0.1, 70 reshuffled epochs with batches of
128 and the final 16 examples retained. L2 Init uses λ=0.001. Soft Reset uses
one Gaussian draw, s=0.6, p=0.1 and retention learning rate 0.1 every batch.
Only Hard Reset restores initial weights at task boundaries.

Each results/diagnostics/crop20 JSON is replaced after every completed task.
The files are progress snapshots, not resumable model checkpoints. After retrieval,
run `python3 scripts/summarize_crop20.py` to check label pairing and compute the
mean and sample SD across three seeds of 20-task mean pre-update batch accuracy.
Compare paired Soft minus Hard scores and inspect the SGD and L2 Init trajectories.
Matching one Hard Reset value alone is insufficient to identify the paper's protocol.

## Results

All 36 runs completed. Label assignments matched across methods and crops for
each task and seed. Values are percentages, mean ± sample SD across three seeds.

| Input | Hard Reset | Online SGD | L2 Init | Soft Reset |
|---|---:|---:|---:|---:|
| Fixed random crop | 54.07 ± 0.37 | 18.55 ± 0.24 | 64.24 ± 0.98 | 46.98 ± 2.33 |
| Center crop | 45.40 ± 0.39 | 18.33 ± 2.67 | 50.16 ± 1.54 | 36.76 ± 2.19 |
| Uncropped | 44.13 ± 0.40 | 18.76 ± 3.36 | 49.17 ± 1.73 | 40.59 ± 0.54 |

Soft Reset trailed Hard Reset for all nine paired comparisons. Uncropped
images brought Hard Reset close to Figure 2 but did not recover the reported
ordering. The [uncropped audit](uncropped-soft-audit.md) investigates this gap.
