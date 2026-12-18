# Soft Reset on uncropped random-label MNIST

Slurm array 1166798, test job 1166795, directory ~/phase1-adam-soft-audit-1218.
The previous 20-task uncropped scores were 44.13% Hard Reset and 40.59%
Soft Reset. Uncropped MNIST is a diagnostic control. Appendix H.1 specifies crops.

## Equation audit

- [Section 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=3)
  defines a batch mean. Minimizing mean cross-entropy gives the opposite sign
  to log-likelihood ascent. The final batch contains 16 examples.
- [Algorithm 1 and Eqs. 18–20](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=6)
  agree with the production step. Predict first, initialize gamma to one,
  sample once, project after one gradient step, interpolate toward the original
  parameters, then evaluate the SGD gradient at the moved point. The sampled
  noise multiplier is sqrt(1 + gamma²(s²−1)). At gamma=1 its derivative is
  (s²−1)/s. The independent manual backpropagation test checks this term.
  Eq. 19 multiplies the base rate by gamma² + (1−gamma²)/s². The reciprocal
  in the sensitivity discussion motivates a separate negative control.
- [Section 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=7)
  specifies separate weights and biases. Our five linear layers have ten
  coefficients. Tying the pair requires adding the two raw gradients before clipping.
- [Appendix H.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=22)
  gives width-based prior standard deviation p/√256, mentions 0.1 and later
  0.05. [Figure 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=27)
  varies p. At s=0.6 and drift rate 0.1 the right panel appears near 48% for
  p=0.1 and 58% for p=0.05. These are visual estimates. The plot does not
  identify the exact settings behind Figure 2.

## Runs

All cases use 10,000 test images, independent uniform labels, 70 reshuffled
epochs per task, batch size 128, LeCun initialization and fixed task ordering
per seed. Start with p=0.05, s=0.6, drift rate 0.1, SGD rate 0.1.

| Index modulo 10 for jobs 0–29 | Change |
|---|---|
| 0 | Previous control p=0.1 |
| 1 | Figure 10 reference p=0.05 |
| 2 | p=0.01 |
| 3, 4 | s=0.5 or 0.8 |
| 5 | Tie layer weight and bias retention |
| 6 | Draw scaled LeCun noise with zero bias noise |
| 7 | Sum the retention loss over examples, leave SGD unchanged |
| 8 | Reciprocal rate multiplier |
| 9 | Interpret s as a variance ratio, use sqrt(s) for the std ratio |

Seed equals index divided by ten rounded down. These 30 runs have 20 tasks
each. Cases 5–9 probe alternative interpretations, not established fixes.
NPZ files contain pre-update accuracy, applied gamma and the original per-tensor
mean-loss gradient before any grouping or batch rescaling. Compare the first
layer around task switches with Figure 4, including step minima and tail batches.

Jobs 30–48 group 93 short runs, seed 0 only, three tasks each. Together with
the first three tasks of five long controls these cover all 90 distinct Figure 10
points and eight additional SGD rates at the reference setting. Compare only
equal horizons. This is a screen, not the full three-seed 200-task sweep.
Nonfinite runs are explicitly marked diverged. Inspect JSON status in addition
to Slurm state. No model checkpoints are saved.

Submit with `sbatch scripts/soft-audit.slurm` in a fresh project copy with
.venv, data/MNIST and logs/. After retrieving results/diagnostics/soft-audit,
run `python3 scripts/summarize_soft_audit.py > results/diagnostics/soft-audit.csv`
alongside the previous crop20 files. Check matching labels and compare each
completed seed against its corresponding Hard Reset run.
