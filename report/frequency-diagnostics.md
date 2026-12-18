# Reset frequency and retention batch size

Slurm array 1165515, directory ~/phase1-adam-frequency-1218. Seed 3, P100 only.
Run `sbatch scripts/frequency.slurm` with the same environment as drift-diagnostics.md.
Use a fresh output directory. Even indices are stationary, odd indices switch labels
once after block 5. All use ten 70-epoch blocks and the original SGD minibatches.

| Indices | Retention estimate |
|---|---|
| 0–1 | Current batch every step, one prior sample |
| 2–3 | Current batch every 10 steps |
| 4–5 | Current batch every 50 steps |
| 6–7 | Current batch every 100 steps |
| 8–9 | Latest 4 batches every step (up to 512 examples) |
| 10–11 | Latest 8 batches every step (up to 1024 examples) |

[Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf#page=6)
starts gamma at one every batch. Minimizing mean cross-entropy reverses the sign
of the log-likelihood ascent step. Only the baseline follows that schedule.
Periodic updates start at step zero and continue across blocks. On skipped steps
gamma is one and retention_size is zero. Ignore placeholder zero gradients there.
The rolling buffers include the present batch, warm up from empty and cross the
label change. They reuse previously trained examples, so compare recovery after
the buffer clears as well as immediately after drift.

At the start of every baseline block, freeze weights and sample 32 independent
full batches from that block, each with 8 independent prior draws. Restore the
training generator afterward. Per tensor, prior_var is mean within-batch sample
variance. batch_var is variance of batch means minus prior_var/8, potentially
negative from sampling error. These estimates concern full batches only.

Run `python3 scripts/summarize_frequency.py > results/diagnostics/frequency.csv`
after downloading blocks, or pass drift for the previous runs. Negative log sums
measure contraction of a pre-existing displacement without subsequent SGD contributions.
Use log sums when products underflow. Accuracy is the mean of pre-update batch accuracies.
Compare stationary blocks 3–5, block 6 recovery and blocks 7–10. Confirm across seeds
and on the 200-task benchmark before claiming an improvement.

In the original stationary run the first hidden weight tensor had mean 1−gamma
of 1.617% over 55,300 steps, compared with 0.029% for the second hidden weight
tensor. This motivates checking the first layer separately.
