# Soft Reset implementation audit

16 December 2026 · revision `3bd6383` · random-label MNIST · Slurm arrays 1159810 and 1160842

## Finding

The one-step optimizer agrees numerically with the update in
[Galashov et al., Algorithm 1 and Eqs. 17–19](https://arxiv.org/pdf/2411.04034#page=6)
under the project's assumptions of mean cross-entropy and a fixed-width Gaussian
prior. The evidence does not justify changing the optimizer in the running jobs.
The prior sampling convention and data protocol remain open questions.

## Implementation and verification

The local and cluster copies of the optimizer, model, task stream, metric and runner
matched by SHA-256. CPU job 1160907 passed 45 tests (the existing optimizer tests
and [a new manual backpropagation check](../tests/test_soft_reset_manual.py)).
To repeat in the project environment, run
`PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q tests/test_optim.py tests/test_soft_reset_manual.py`.

| Component | Check |
|---|---|
| Prediction and Eq. 25 | The model predicts before seeing the update. Each batch accuracy has equal weight, including the 16-image final batch. |
| Drift, Eqs. 10–11 | Each batch starts at unit retention. One prior draw and one descent step on mean cross-entropy implement ascent on mean log likelihood. The result is clipped to [0,1]. Batch reduction is an assumption. |
| Sharing | Ten coefficients for five linear layers, with separate weights and biases, agree with Section 5. |
| Eqs. 17–19 | Interpolation is toward the original parameters. The step size is multiplied by γ² + (1 − γ²)/s². Gradients are evaluated at the interpolated parameters. Eq. 18 and Eq. 43 agree despite reciprocal wording in the sensitivity discussion. |
| Proximal | The factor multiplying the gradient cancels the reciprocal in the penalty in Eqs. 41–43. Existing tests cover multiple steps on a small model. No full Proximal experiment was run for this audit. |

The manual check uses a four-hidden-layer MLP, double precision, synthetic inputs
and batch sizes 128, 128, 16 and 128. It computes the gradient with respect to the
sampled parameters by explicit backpropagation. At γ = 1, the sampled parameter
derivative is θ − θ₀ + (s² − 1)ε/s, where ε includes the prior scale. The test
compares logits, all ten retention values and every updated parameter at absolute
tolerance 1e-10. It checks the chosen noise distribution's update on CPU.
It cannot establish the authors' initializer, preprocessing or CUDA trajectory.

## Open choices

[Appendix C and D.1](https://arxiv.org/pdf/2411.04034#page=21) motivate two ways
to sample the perturbation used to estimate retention. Our code implements D.1's
width rule with one Gaussian standard deviation p/√256 for every tensor. A literal
Algorithm 1 draw from our LeCun initializer would use a truncated distribution
with layer-specific fan-in and zero bias draws. At p = 0.1, before the γ-dependent
multiplier, the first layer would have standard deviation 0.00417 rather than
0.00625. Biases would receive zero noise. At unit retention both scales are
multiplied by s. This perturbation affects the estimate of γ, not a direct noise
addition to the trained weights. The authors' precise initializer remains unknown.

The project uses the test split, independent uniform labels and a fixed crop per
image. D.1 describes a random subset and label permutation, while Section 5
describes random labels. Crop refresh frequency is unclear. The 70-epoch
interpretation follows Figure 4 despite D.1. Figure 10 varies s and p, and D.1
selects settings by cumulative error. The current six runs keep s fixed at 0.6.
The baseline Hard Reset discrepancy warrants checking shared data choices too.

## Evidence from stored retention values

Seed 0, first 150 task changes (zero-based task IDs 1–150). Entries are the mean
of 100 × (1 − γ) for the first hidden weight matrix. Each batch range is one-based
within the incoming task. Only the first 32 batches are logged in detail.

| Setting | Batch 1 | Batches 2–10 | Batches 11–32 |
|---|---:|---:|---:|
| Original, ηγ = 0.1 and p = 0.1 | 11.206% | 1.207% | 0.281% |
| ηγ = 0.01 | 3.755% | 0.618% | 0.015% |
| p = 0.05 | 6.979% | 0.886% | 0.190% |

All three settings respond at task changes. Lower ηγ weakens both the initial
response and subsequent resets. These data describe one seed and do not establish
why accuracy differs. The earlier hypothesis that the original resets were too
strong is unproven.

## Next controlled comparison

Keep the existing baseline and isolate the prior draw first. Compare fixed-width
Gaussian against a fresh LeCun draw scaled by p, holding the initial model,
batch order, data, s, p and both learning rates fixed. Use a separate calibration
seed for 30–50 tasks, record cumulative error and boundary retention, then verify
any improvement across the original seeds over 200 tasks. Separately test label
permutation with Hard Reset and Soft Reset before attributing a baseline shift to
the optimizer. Keep all variants, including unsuccessful ones.
