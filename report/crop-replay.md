# Cropped MNIST and task-four replay

Slurm array 1168702 in ~/phase1-adam-crop-replay-1219. Tests run in job 1168701.
Submit from a fresh staged copy with .venv, data/MNIST and logs/ using
`sbatch scripts/crop-replay.slurm`. Each output directory is created once.
Use a new output root for retries, or archive the previous output first.

Indices 0–23 run twenty 70-epoch tasks on seed 0, 1 or 2. Within each crop
schedule, they compare Hard Reset and Soft Reset with the following
(p, s, retention learning rate) settings at SGD learning rate 0.1.

| Setting | Parameters |
|---|---|
| Original | (0.1, 0.6, 0.1) |
| Figure 10 reference | (0.05, 0.6, 0.1) |
| Short-sweep winner | (0.05, 0.5, 0.001) |

Both schedules use 24×24 crops. Fixed crops reuse an offset per image.
Redrawn crops sample an offset each time an image is presented. Seeds
match labels, batch order and initial weights across the two schedules.

Indices 24–29 replay task four on fixed crops and on uncropped inputs, each
with three seeds. Train the short-sweep winner through task three, then
save the model and RNG state. Each branch sees identical task-four batches.
The learned branch continues Soft Reset. The partial branch applies a
single gamma=0.4 reset toward initialization followed by plain SGD.
The full branch starts from the original weights and uses plain SGD.
Compare first-epoch and full-task pre-update accuracy.

Each NPZ contains ordered per-batch pre-update accuracy and batch size.
Soft Reset also stores applied gamma and the raw gradient for every tensor.
Use equal-size full-batch windows near switches and within tasks and inspect
the 16-example tails and subsequent steps separately. Tensor order and
settings are in meta.json. Logs record label hashes and accuracy. A complete
marker is written only after all traces for that job have been saved.

## Final results

All 30 Slurm jobs completed and wrote their completion markers. The table
reports mean pre-update online accuracy (%) over 20 tasks, averaged across
seeds 0–2.

| 24×24 crop schedule | Hard Reset | Original Soft Reset | Figure 10 reference | Short-sweep winner |
|---|---:|---:|---:|---:|
| Fixed random crop | 54.09 | 46.98 | 39.86 | 20.21 |
| Redrawn random crop | 12.54 | 12.80 | 12.79 | 13.07 |

All three Soft Reset settings trailed Hard Reset on every seed with fixed
crops. With redrawn crops, all three had a small advantage on every seed,
with mean accuracy around 13% for all methods.

### Task-four replay

Each cell gives first-epoch / full-task online accuracy (%).

| Input | Seed | Continue learned Soft Reset | Partial reset + SGD | Full reset + SGD |
|---|---:|---:|---:|---:|
| Fixed 24×24 | 0 | 9.62 / 15.81 | 9.48 / 79.23 | 10.27 / 54.42 |
| Fixed 24×24 | 1 | 9.23 / 60.43 | 10.34 / 80.14 | 9.68 / 54.92 |
| Fixed 24×24 | 2 | 10.26 / 36.78 | 9.84 / 80.21 | 9.38 / 54.65 |
| Uncropped | 0 | 9.50 / 17.29 | 9.90 / 71.67 | 10.06 / 43.62 |
| Uncropped | 1 | 10.04 / 28.29 | 9.98 / 75.55 | 9.85 / 44.42 |
| Uncropped | 2 | 10.29 / 12.39 | 10.48 / 73.48 | 10.59 / 43.65 |

All branches scored near chance in the first epoch. Over the full task,
the partial reset beat both alternatives on all six paired replays.

## Reproduction assessment

- The fixed-crop runs recovered the earlier 20-task Hard Reset and
  original Soft Reset means. The replay also recovered the qualitative
  advantage of a boundary-aware partial reset over starting from scratch,
  consistent with the paper's oracle comparison in Appendix K.1.
- The [Figure 2 result](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=8)
  for automatic Soft Reset on random-label MNIST remains unreproduced.
  The fixed-crop ordering is reversed, and the redrawn-crop scores fall
  well below the reported accuracy. These comparisons cover the first
  20 tasks, whereas Figure 2 spans 200.
- The replay uses the known task boundary at task four. Whether learned
  retention can produce a useful reset at that transition, and sustain
  adaptation over many transitions, remains open. The authors' exact
  crop schedule, batch construction and Figure 2 hyperparameters are
  also unresolved.
