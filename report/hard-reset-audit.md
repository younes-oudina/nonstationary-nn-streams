# Hard Reset audit on random-label MNIST

Slurm array 1165793 in ~/phase1-adam-hard-audit-1218. Base revision 3bd6383 plus local
diagnostic changes. CPU test job 1165792. One P100 per case, at most four at once.
This screen uses seeds 0–2, two successive label assignments per seed and case.
Only the archived runs cover all 200 tasks.

## Evidence and open choices

[Figure 2 and Section 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=8)
show Hard Reset around 44% by eye. The text describes SGD from scratch as reaching
roughly 50%. Neither is a precise numerical target for choosing settings.
Archived 70-epoch means across 200 tasks were 54.47%, 53.90%, 53.33% by seed.
The cross-seed mean is 53.90%. Within-seed task standard deviations were 0.65–0.75
percentage points. Two-task screening cannot replace full confirmation.

[Appendix H.1, pp. 22–23](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=22)
and the implementation agree on a fixed set of 10,000 images, division by 255,
24×24 random crops, four 256-unit ReLU hidden layers without normalization,
batch size 128, constant-rate SGD and resetting all parameters at boundaries.
The core code restores the original weights and biases. Plain SGD has no momentum
state to carry over. We verify equality at each restart. The split, initializer,
reuse of crops, final batch handling and exact interpretation of random labels
are unresolved. Section 5 describes random choice while H.1 describes permutation.

Equation 52 averages pre-update minibatch accuracies equally. Each epoch has 78 full
batches and a final 16-image batch. The alternative example-weighted average can
differ by at most 1/79 − 16/10000, or 1.11 percentage points. Weighting alone
cannot explain the observed gap. Same-batch post-update scores are leakage checks
only. Last-epoch accuracy is separate from task-average accuracy.

H.1 assigns 400 epochs to data efficiency, but Figure 4b spans approximately
110,000 steps over 20 tasks, consistent with 70 × 79 × 20 = 110,600 versus
632,000 at 400 epochs. We keep both interpretations. Constant learning rate
and no horizon-dependent schedule allow exact prefix comparisons.

## Design fixed before inspecting results

| Array index | Change |
|---|---|
| 0–15 | Full factorial. Add 8 for train subset instead of test, 4 for permuted instead of independent labels, 2 for PyTorch instead of LeCun, 1 for redrawing instead of fixed crop per image. |
| 0, 12 | Extend to 400 epochs. Index 12 uses train subset and permuted labels. |
| 16–23 | As 0 except SGD rates 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.5, 1.0 respectively. Include index 0 for 0.1. |
| 24–29 | As 0 except drop tail, fresh initialization at second task, center crop, uncropped 28×28, new fixed crop per task, repeat first shuffle each epoch, respectively. |

All cases save cumulative scores at epochs 1, 50, 60, 70, 80 and 100 plus 400
where available. Use 70 as the primary Figure 4 comparison. Compare learning rates
by cumulative error at equal steps per H.1. Do not select by proximity to 44%.
Center and uncropped controls intentionally deviate from the paper. Uncropped
images change the first layer width. The train subset uses subset seed 0.
The fresh reset contrast concerns task 2 only. The runner records any nonfinite
training as a failure even if the Slurm process completes.

## Reproduction

From a fresh project copy with .venv, data/MNIST and logs/ available, submit
`sbatch scripts/hard-audit.slurm`. Use a fresh results directory on repeat runs.
Each results/diagnostics/hard-audit/NN/sX-tY.json records configuration, overrides,
hardware and metrics. The paired NPZ contains per-batch pre, post, loss and size.
Run `python3 scripts/summarize_hard.py > results/diagnostics/hard-audit.csv`
after downloading. The summary averages tasks within seed then reports the mean
and sample standard deviation over seeds. Validate any candidate against L2 Init
and the entire trajectory before attributing the gap to a protocol choice.

## Launch history

Array 1165779 was stopped after a configuration error before training. The corrected
runner sets the optimizer to SGD and requests Hard Reset separately. The test now
builds the production method for all 30 cases. Only array 1165793 supplies results.

## Initial validation (seed 0, task 0 only)

All 132 tests passed locally and on the cluster. Case 00 at epoch 70 exactly
reproduced the archived first task (0.5540093806509946). Values below are
cumulative pre-update accuracy percentages on the same initial label assignment.

| Initialization and crop | 50 | 60 | 70 | 80 | 100 | 400 |
|---|---:|---:|---:|---:|---:|---:|
| LeCun fixed | 39.22 | 47.99 | 55.40 | 60.98 | 68.78 | 92.20 |
| LeCun redraw | 12.12 | 12.39 | 12.66 | 12.94 | 13.50 | — |
| PyTorch fixed | 13.08 | 14.83 | 17.40 | 20.87 | 30.28 | — |
| PyTorch redraw | 10.48 | 10.60 | 10.69 | 10.80 | 10.96 | — |

These controls show strong protocol sensitivity. They do not identify the
authors' settings. The 400-epoch reading increases the discrepancy in case 00.

## Completed array 1165793

All 30 jobs completed. Of 180 task records, 171 had finite trajectories and
verified 70-epoch means. Three of six trajectories diverged at SGD rate 0.5
and all six at 1.0. Both cases are excluded from the complete-case summary.
All six case 00 scores at 70 epochs matched the corresponding archived tasks
within 3e-16. The following percentages are means ± sample SD across three
seeds after averaging the two tasks per seed.

| Case | Protocol at 70 epochs | Online accuracy (%) |
|---|---|---:|
| 00 | Reference | 54.05 ± 0.75 |
| 01 | Redraw each visit | 12.51 ± 0.08 |
| 02 | PyTorch initialization | 16.50 ± 0.42 |
| 04 | Permuted labels | 53.60 ± 0.40 |
| 08 | Training subset | 54.83 ± 0.76 |
| 12 | Training subset and permuted labels | 54.66 ± 0.64 |
| 21 | SGD rate 0.05 | 35.44 ± 0.71 |
| 24 | Drop incomplete batch | 55.27 ± 0.47 |
| 25 | Fresh initialization on second task | 54.10 ± 0.45 |
| 26 | Center crop 24×24 | 45.35 ± 0.33 |
| 27 | Full 28×28 input | 44.41 ± 0.51 |
| 28 | Random crop per image per task | 53.66 ± 0.53 |
| 29 | Repeat shuffle order | 55.95 ± 0.59 |

The reference reached 38.11%, 46.60%, 54.05%, 59.79%, 67.83% and 91.96%
at 50, 60, 70, 80, 100 and 400 epochs. Case 12 reached 92.07% at 400.
SGD rate 0.1 minimized 70-epoch cumulative error among complete rate cases.
Center and full images approach Figure 2 but neither follows H.1's random crop.
The full input also changes the model. Test both controls against L2 Init and
Soft Reset alongside the reference before drawing conclusions about preprocessing.
See results/diagnostics/hard-audit.csv for all complete cases and horizons.
