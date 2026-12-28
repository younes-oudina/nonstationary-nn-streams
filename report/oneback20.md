# Single-backward Soft Reset on random-label MNIST

One-backward reached **67.15 ± 0.77%** mean online accuracy over 200 tasks against
**66.79 ± 0.16%** for original Soft Reset. The clearest difference was runtime.
The one-backward runs used 60.4% less recorded training time. With only three
paired seeds, the 0.36 percentage point accuracy advantage does not establish
superiority or equivalence.

![Online accuracy, cumulative time and per-seed wall times](../results/figures/phase1/oneback-performance.png)

[Vector figure](../results/figures/phase1/oneback-performance.pdf) · [Archived runs](../results/phase1/oneback/) · [20-task scores](../results/phase1/oneback/screening.csv)

Lines show three-seed means without smoothing. Shading spans one sample SD.
Accuracy averages the fraction correct before learning each minibatch, weighting
all 5,530 minibatches per task equally. Bars show Slurm elapsed time on P100s.

| Seed | Original (%) | One-backward (%) | Difference (pp) | Original min | One-backward min |
|---|---:|---:|---:|---:|---:|
| 1 | 66.61 | 66.80 | +0.19 | 114.86 | 52.28 |
| 2 | 66.85 | 66.61 | −0.23 | 130.82 | 51.19 |
| 3 | 66.91 | 68.03 | +1.12 | 135.70 | 47.43 |
| Mean | 66.79 | 67.15 | +0.36 | 127.13 | 50.30 |

The ratio of mean recorded times is 2.53×. Original times include some
checkpoint overhead. One-backward excludes file writes. Using the same Slurm
wall-clock measure for both gives 127.21 vs 50.44 minutes (2.52×). These
are observed runtimes on different P100 allocations, not isolated kernel benchmarks.

| Tasks | Original (%) | One-backward (%) |
|---|---:|---:|
| 1–20 | 59.11 | 57.59 |
| 21–200 | 67.64 | 68.21 |
| 151–200 | 68.33 | 67.81 |

The seed-0 winner (0.012, 61.61%) fell to 52.79% on seeds 1–3. We chose
0.014 because it led the three candidates on those seeds (57.86% vs 51.31%
at 0.020). The 200-task runs reuse these streams, so they test persistence.
The final 50 tasks show greater variation for one-backward. Seed 1 reached
62.96% against 70.50% for the original, whereas seeds 2 and 3 favored
one-backward. The aggregate masks these differences.

## Derivation and retention

For one tensor let $d=\\theta-\\theta_0$ and $g=\\nabla L(\\theta)$.
With the noise removed, the derivative of $L(\\theta_0+\\gamma d)$ at
$\\gamma=1$ is $g^\\top d$. One projected descent step gives
$\\lambda=1-\\gamma=\\min(1,\\eta[g^\\top d]_+)$. With $s=1$ the learning rate
is constant. We reuse the gradient at the original weights for the SGD step,
giving $\\theta^+=\\theta-\\alpha g-\\lambda d$. In contrast,
[Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=6)
estimates retention with noise and reevaluates the gradient after resetting.
Holding the reset vector $r$ and learning rate fixed, gradient reuse changes
the update by at most $\\alpha L_g\\|r\\|$ for an $L_g$-Lipschitz gradient along
the reset segment. This bound does not cover changes in retention or noise.
The experimental control uses the tuned original settings $s=0.6$, $p=0.1$,
one retention step and rate 0.015. The comparison combines these changes.

![Reset strength and frequency per seed](../results/figures/phase1/oneback-retention.png)

[Vector figure](../results/figures/phase1/oneback-retention.pdf)

Across the ten equally weighted tensors, mean reset strength was about
0.000151. A positive reset occurred in 28.3% of tensor updates. This is
different from counting batches where any tensor resets. The original
archives contain minima and switch snapshots, so they cannot supply a
comparable whole-task mean retention curve.

## Reproduction and screening

Run `python scripts/plot_oneback.py` with NumPy and Matplotlib to verify the
archived pairs and regenerate both figures and the screening CSV. The
[original controls for seeds 1 and 2](../results/phase1/gamma/gamma1confirm/)
are stored once. Preserve array IDs when copying JSON from Slurm into
`results/phase1/oneback/`. The [accounting export](../results/phase1/oneback/slurm.psv)
uses elapsed seconds excluding queue time.

Slurm array 1192258 uses seed 0 for selection. Indices 0–4 correspond to
η = 0.005, 0.010, 0.015, 0.025 and 0.050. Run `mkdir -p logs` and
`sbatch scripts/oneback20.slurm` with the project environment and MNIST prepared.

The stream matches the 20-task random-label MNIST sweep. It uses 10,000
fixed images, fixed 24×24 crops, independent uniform labels per task, a
LeCun-initialized four-hidden-layer 256-unit ReLU MLP, 70 epochs and batches
of 128 including the final 16 examples. Each task contains 5,530 updates.

For each weight tensor and bias tensor separately compute d = θ − θ₀,
g = ∇L(θ), λ = clip(η⟨g,d⟩, 0, 1), then θ ← θ − 0.1g − λd.
All quantities use pre-update parameters. No stochastic perturbation,
second backward pass, normalization or adaptive weight learning rate is used.

Each JSON in `results/diagnostics/oneback20/<array>/` contains pre-update
online accuracy, reset statistics by tensor and synchronized training time.
Task seconds include stream generation, updates and online metric collection.
Training seconds sum those durations, excluding setup, summaries and disk I/O.
The wrapper logs process wall time including startup. Slurm queue time is
separate. Compare speed only on matched hardware using the same timing scope.

Rank settings by mean online accuracy over the 20 tasks. Report tasks 11–20
separately to check for deterioration. Seed 0 is exploratory. Independent
seeds are needed before drawing conclusions about the method.

## Finer seed-0 sweep

Array 1193088 uses the same runner, task stream and timers as 1192258.
Run `sbatch scripts/onebackfine.slurm` for indices 0–7 at η = 0.012, 0.013,
0.014, 0.016, 0.017, 0.018, 0.020 and 0.022 respectively. Compare with
the existing η = 0.015 result from 1192258 rather than duplicating that run.

## Validation on seeds 1–3

Array 1193202 (`sbatch scripts/oneback-valid.slurm`) reserves index 0 for
the original Kγ = 1, ηγ = 0.015 Soft Reset control on seed 3. Indices
1–3, 4–6 and 7–9 run seeds 1, 2 and 3 respectively, each in rate order
0.012, 0.014 and 0.020. Use the completed ηγ = 0.015 controls for seeds
1 and 2 from array 1186002. Exclude tuning seed 0 from validation averages.

One-backward task seconds are durations. Original Soft Reset task seconds
are cumulative, so take the final value for the whole run. Compare Slurm
elapsed times separately for a common end-to-end measure excluding queues.

## 200-task confirmation

Array 1193436 (`sbatch scripts/oneback-confirm.slurm`) runs original Soft
Reset at 0.015 for seed 3 (index 0) and one-backward at 0.014 for seeds
1–3 (indices 1–3). Outputs are under `results/diagnostics/oneback200/1193436/`.
Use the completed 200-task controls from array 1186691 for seeds 1 and 2.
Timing conventions match the validation runs above. Since these seeds
informed rate selection, report tasks 21–200 separately from the first 20.

## CIFAR-10 transfer test

Array 1196974 uses [oneback-cifar.slurm](../scripts/oneback-cifar.slurm)
on seeds 0–2 to match the existing CIFAR-10 controls. We transfer η = 0.014
without tuning, with fixed 28×28 crops, 70 epochs and 200 tasks. This shorter
epoch setting follows the project controls. The step count in Figure 4
suggests a longer horizon. Outputs go to
`results/diagnostics/cifar-oneback200/1196974/` on Slurm. Results pending.
