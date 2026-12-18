# Why does Soft Reset trail Hard Reset on random-label MNIST?

17 December 2026 · Phase I diagnostic study · Galashov et al. (NeurIPS 2024)

## Confirmation · 18 December 2026

All 22 follow-ups in arrays 1163045 and 1163061 completed successfully. The
downloaded files matched the cluster checksums. **The full-batch pilot did
not replicate.** Keep the original batch policy as the baseline.

The following percentages compare the first 20 tasks of the original runs
with the same tasks under full batches. The final column is the change in
Soft minus Hard, in percentage points.

| Seed | Original Soft | Full Soft | Original Hard | Full Hard | Change in gap |
|---|---:|---:|---:|---:|---:|
| 0 | 48.33 | 43.41 | 54.40 | 55.74 | -6.26 |
| 1 | 48.32 | 45.56 | 54.19 | 55.26 | -3.83 |
| 2 | 44.29 | 39.69 | 53.68 | 54.88 | -5.80 |
| Mean | 46.98 | 42.89 | 54.09 | 55.29 | -5.30 |

Soft Reset fell on every confirmation seed. Its full-batch mean declined
from 46.18% on tasks 1–10 to 39.59% on tasks 11–20. Hard Reset was stable
at 55.38% and 55.21%. The short update harms the next prediction in the
replay, but removing it did not improve sustained accuracy across seeds.

The strongest diagnostic signal is reset timing. Allowing learned resets
only during the first 32 batches of each task achieved 70.92% on seed 3
(70.64% then 71.20% across halves). A fixed boundary reset achieved 76.45%.
Both controls use known boundaries. Neither is an automatic reproduction.
Scaling the short step alone achieved 45.31% over 20 tasks despite its
immediate benefit. Test a boundary-blind drift detector against the original
method on matched seeds before attributing the gap to reset timing alone.

### Seed 3 follow-ups



Each row uses the same seed and task prefix for both methods. The last column measures the change in the Soft minus Hard gap relative to the original protocol on that same prefix. Values are percentages or points.

| Protocol | Tasks | Soft | Hard | Gap | Change in gap |
|---|---:|---:|---:|---:|---:|
| original | 20 | 47.73 | 54.69 | -6.96 | +0.00 |
| drop | 20 | 57.29 | 55.86 | +1.43 | +8.39 |
| scaled | 20 | 45.31 | 55.91 | -10.60 | -3.64 |
| permute | 5 | 46.84 | 54.84 | -8.00 | +1.03 |
| train | 5 | 48.61 | 54.98 | -6.37 | +2.66 |
| redraw | 5 | 12.76 | 12.55 | +0.21 | +9.24 |
| iid | 5 | 60.94 | 59.10 | +1.84 | +10.86 |
| pytorch | 5 | 36.38 | 16.48 | +19.90 | +28.93 |

### Controls on the original data

| Policy | Tasks | Accuracy | Original Soft | Difference |
|---|---:|---:|---:|---:|
| tail-sgd | 20 | 49.36 | 47.73 | +1.63 |
| constant-lr | 20 | 47.64 | 47.73 | -0.09 |
| window | 20 | 70.92 | 47.73 | +23.19 |
| oracle | 20 | 76.45 | 47.73 | +28.71 |
| sgd | 20 | 18.41 | 47.73 | -29.33 |

## Original seed 3 pilot

The last 16-example batch disrupted the next prediction in the pilot.
In the original run the strongest first-layer weight reset occurred on the
*next* batch in 19 of 20 tasks. The labels did not change at those points.
With full batches only, 15 of 20 strongest resets occurred at the start of
a task. All 20 original accuracies reproduced the saved seed-3 run exactly.

| Seed 3, 70 epochs | Tasks 1–10 | Tasks 11–20 | All 20 |
|---|---:|---:|---:|
| Soft Reset, original batches | 46.11% | 49.35% | 47.73% |
| Hard Reset, original batches | 54.67% | 54.71% | 54.69% |
| Soft Reset, SGD only on short batches | 48.30% | 50.43% | 49.36% |
| Soft Reset, full batches only | 60.50% | 54.08% | **57.29%** |
| Hard Reset, full batches only | 55.90% | 55.82% | 55.86% |

Dropping the remainder improved Soft Reset by **9.56 percentage points** and
Hard Reset by 1.17. The gap shifted from −6.96 to +1.43 points. Scoring
the original Soft Reset by example instead of by batch gave 47.76%, only
0.03 points higher. A scoring artifact therefore cannot explain the gain.

This is a calibration result. The gap was negative again over tasks 11–20.
The full-batch first-layer minimum γ reached 0.315, still far below the roughly
0.9 visible in Fig. 4. Hard Reset also remains well above Fig. 2. Neither
the published 200-task ranking nor the exact drift dynamics are established.
The confirmation above supersedes this initial interpretation.

![Online accuracy for the first 20 tasks and one-step interventions](../results/figures/phase1/reset-probe.png)

### Why the last batch matters

10,000 images give 78 batches of 128 and a remainder of 16. The original loop
takes a mean cross-entropy step on each batch with the same base learning rate.
A single example in that last batch has eight times the coefficient it would
have in a full batch. This does **not** make every gradient eight times as
large. It makes the mean gradient more variable. A step can harm predictions
on the next batch, even though the labels have not changed. Soft Reset can
interpret the sudden loss increase as evidence of drift.

Dropping the remainder skips 0.16% of examples per epoch, chosen anew by the
shuffle. It removes 70 of 5,530 steps per task and also changes how later noise
draws align with examples. The replay below isolates the immediate effect
without those confounds. We use average online accuracy to compare unequal
step counts. Raw cumulative errors are only comparable at equal horizons.

### Matched replay

We replay each within-task epoch transition from the same model state. The
short batch, following 128 examples, and random draws are identical in all four
branches. Predictions are scored before training on the next batch. Only the
ordinary branch is committed. A unit test verifies that model weights, RNG
state, retention, and logits match the unmodified trajectory. This isolates an
immediate causal effect on the sampled states. The transitions within a run
are correlated and do not provide independent replicates.

Local CPU, seed 4, three tasks with 69 within-task transitions each. The
percentages below refer only to the next batch, not a whole task.

| Preceding action on 16 examples | Next accuracy | Next cross-entropy | First-layer reset | First-layer reset over 10% |
|---|---:|---:|---:|---:|
| Ordinary Soft Reset | 24.42% | 2.307 | 4.295% | 23/207 |
| SGD without reset | 24.54% | 2.299 | 4.266% | 25/207 |
| Same reset, parameter step × 1/8 | 51.38% | 1.533 | 0.002% | 0/207 |
| Skip the update | 48.43% | 1.572 | 0.035% | 0/207 |

Reducing only the parameter step increased next-batch accuracy in 202 of 207
comparisons. It preserved the same γ estimate for the short batch. Disabling
only its reset barely changed the result. The strongest immediate explanation
is a disruptive gradient step, followed by a large drift response. This does
not prove that smaller steps will improve the entire stream or that the
authors dropped short batches.

A second CPU replay on the cluster (seed 3) confirmed the effect in 207 more
transitions. The ordinary, SGD-only, scaled and skipped branches scored
24.93%, 25.13%, 52.02% and 49.10% on the next batch. Scaling improved
202/207 paired predictions measured by batch accuracy. The mean first-layer
reset dropped from 3.949% to 0.004%. This is corroboration across two seeds,
not a confidence interval over 414 independent tasks.

## Protocol audit

References use the [published NeurIPS version](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf). The numbering
differs from arXiv. In particular, the printed paper defines a batch mean in
Section 2, which resolves a question left open in our [earlier audit](soft-reset-audit.md).

| Component | Paper | Our implementation and diagnostic consequence |
|---|---|---|
| Target | [Fig. 2, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=8) | The light blue curve is one-step Soft Reset. The green Bayesian curve and multi-step Proximal results are separate methods. Approximate late values are 60% Soft and 44–45% Hard. The 200-task baseline gave 47.66% and 53.90% over the last 50. |
| Tasks and epochs | [H.1, pp. 22–23](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=22) and [Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=9) | H.1 assigns 400 epochs to the data-efficient regime, whereas the plot covers about 110k steps in 20 MNIST tasks. At 70 epochs the alternatives give 109,200 or 110,600 steps. The axis alone cannot resolve them. A 400-epoch run would give about 630k. Earlier 400-epoch results also changed initialization. |
| Batch shape and order | Section 2 describes a fixed batch size, H.1 gives 128. | Our old stream reshuffles without replacement each epoch and keeps 16 examples as a separate step. Test fixed-size batches and sampling with replacement. The publication does not specify how the remainder was handled. |
| Labels and inputs | H.1 specifies a fixed random subset of 10,000, permuted labels, random 24 × 24 crops and division by 255. Section 5 describes random labels. | Original data are the test split, one fixed crop per image, independent uniform labels, and reshuffled batches. Test shuffling the existing labels, switching to a fixed training subset and drawing new crops each exposure separately. Pixel range and flattened dimension 576 match. |
| Architecture | H.1 specifies four 256-unit ReLU hidden layers without normalization. | Same network, ten logits. LeCun truncated-normal weights and zero biases are our choice. Test PyTorch defaults. Hard Reset restores the same initial parameters each task. The authors do not fully specify the initializer or fresh versus reused hard resets. |
| Online scoring | [Eqs. 52 and Section 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=22) | Predictions precede learning. Each batch gets equal weight. The probe also computes example-weighted accuracy on the identical trajectory to distinguish scoring from training effects. |
| Drift estimate | [Algorithm 1 and Eqs. 10–11](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=5) | One draw, one step from γ = 1, clamped to [0,1], separate weights and biases per layer. Negative mean log likelihood is minimized. Noise enters the estimate, not the SGD update. Manual chain-rule checks pass. |
| Reset and learning rate | [Eqs. 18–20](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=6) | Interpolate toward initial weights, then compute gradients there using α[γ² + (1−γ²)/s²]. The constant-rate control removes only the multiplier, keeping the reset. |
| Prior and tuning | H.1, [Fig. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=27) | The paper uses ν (called p in the code), mentions 0.1 and 0.05, and plots several settings. Our default prior SD is 0.1/√256, with s = 0.6 and both learning rates 0.1. The authors select by cumulative error. Their exact winning combination is uncertain. [Changing p or the drift rate alone](mnist70-slurm.md) and [LeCun prior draws and larger s](prior-s-diagnostics.md) did not help under the original batching. Interactions remain possible. |
| Detecting changes | [Fig. 4 and Appendix K.1, Fig. 16](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=29) | Previously we logged the first 32 batches plus a minimum without its location. For 558 of the original 600 tasks, the first-layer weight minimum was strictly lower after batch 32 than within those batches. This comparison alone is weak because many more batches occur later. We now record the index and test whether it coincides with a short-to-full transition. |
| Other benchmarks | Fig. 2 | This mechanism cannot explain the Permuted MNIST discrepancy. Its 10,000 images divide evenly into 625 batches of 16. The data and initialization controls deserve separate evaluation there. |

## Experiment design and interpretation

The first five runs use the same calibration seed 3, 20 tasks, 70 epochs,
10,000 test images, uniform labels fixed per task, fixed 24 × 24 crops,
LeCun initialization and α = ηγ = p = 0.1, s = 0.6. The primary contrast
is the change in the Soft minus Hard gap when keeping only full batches.
An improvement shared equally by Hard Reset could indicate an easier task.
A larger gain for Soft Reset points to an interaction with the reset mechanism.

The additional controls separate overlapping explanations. They must be
compared at the same horizon. A positive screen requires replication.

| Comparison | What it can distinguish |
|---|---|
| Original vs full batches, both methods | Effect of the entire batch policy, including 70 fewer updates and different noise alignment. |
| Original vs tail-sgd | Retain every example and prior draw but force γ = 1 on the short batch only. This suppresses both interpolation and its learning-rate boost. |
| Original vs scaled | Reduce only the parameter step on 16 examples by 16/128. Retain the drift calculation, exposures and step count. Test both Hard and Soft. This is a diagnostic modification, not a reported paper setting. |
| Original vs constant-lr | Keep learned interpolation and suppress the adaptive step multiplier. |
| Window vs oracle vs SGD | Apply learned resets only on the first 32 steps, or set γ = 0.4 on the first step of each new task and 1 elsewhere, or never reset. The first two controls know boundaries and are excluded from the main ranking. They test whether useful transfer is possible when timing is supplied. |
| Full batches vs iid | Same number of full-size updates with fresh independent draws with replacement. Match the first five tasks only. |
| Permute, train, redraw, pytorch vs original | Each varies one data or initialization choice for five tasks under both Hard and Soft Reset. These are screening tests. |
| Full batches on seeds 0–2 | Compare with the first 20 tasks of the archived 200-task runs by method and seed. Report the paired effects before considering full 200-task reruns. |

### Files and execution

- [Diagnostic runner](../scripts/probe_resets.py) records epoch accuracy, example and batch means, the location of each minimum γ, applied and proposed reset magnitudes, and the counts below γ = 0.9. JSON task and step indices are zero-based. Text task numbers start at 1.
- [Replay](../scripts/replay_tail.py) restores both parameters and the random generator before each branch. The label switch between tasks is deliberately excluded.
- [Full-batch option](../scripts/run_phase1.py) passes `--drop-last` to the [stream](../src/softresets/data/streams.py) and separates output folders. Defaults and existing result files remain unchanged. The original Slurm probe filtered the same batches in the diagnostic loop. The regression test compares the retained examples and labels exactly.
- [Summary](../scripts/summarize_probe.py) validates counts and compares matched prefixes. Interim rows can have different horizons. Use completed rows for conclusions.

| Slurm jobs | Cluster directory | Coverage |
|---|---|---|
| 1163018, 1163031 | `~/phase1-adam-probe-1217` | Main five seed-3 controls |
| 1163037 | Same | Three-task CPU counterfactual, seed 3 |
| 1163045 | Same | Timing, learning-rate and data controls |
| 1163061 | `~/phase1-adam-confirm-1217` | Two scaled-step runs and six full-batch confirmation runs |

All five main GPU runs and both CPU replays finished. The other controls and
three-seed confirmation are separate follow-ups. The 128 local tests passed.
A real MNIST epoch with the standard runner's new flag yielded identical
accuracy and minimum retention to the diagnostic filter. A full real task
contained 5,460 batches of 128 and 698,880 example presentations.
The independent local CPU replay used seed 4. The project keeps diagnostic
JSONs outside the 200-task folders. They are ignored by Git. Run commands
from the repository root with the dependencies installed. On Slurm the
launchers expect a populated `.venv`, the raw MNIST files and a `logs` directory.
These submission examples are for fresh runs. Do not duplicate queued jobs.

```bash
mkdir -p logs
sbatch scripts/probe-resets.slurm
sbatch scripts/confirm-tail.slurm
for seed in 3 4; do
  PYTHONPATH=src python scripts/replay_tail.py --device cpu --seed "$seed" --tasks 3
done
python scripts/summarize_probe.py --seed 3
python scripts/summarize_probe.py --seed 4
python scripts/summarize_probe.py --confirm
python scripts/plot_reset_probe.py
PYTHONPATH=src python -m pytest -q
```

To resume a stopped diagnostic, use its original cluster directory and code
with the same Slurm array index. The diagnostic runner checks its script
hash before reloading a checkpoint. The local version includes the later
scaled-step control and formatting changes. The two cluster copies are
kept separate. The replay is a short fresh run rather than a resumable job.

For a new standalone full-batch check using the standard runner, choose
a fresh output location and apply the same flag to both methods.

```bash
for method in soft-reset hard-reset; do
  PYTHONPATH=src python scripts/run_phase1.py random_label_mnist "$method" \
    --init lecun --seed 3 --device cuda --tasks 20 --epochs 70 --drop-last \
    --output "results/diagnostics/manual-full/$method-3.json"
done
```
