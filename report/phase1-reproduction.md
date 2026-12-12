# Phase I reproduction of Automatic Soft Reset

This study targets the two MNIST panels in Figure 2 of Galashov et al. (NeurIPS 2024) and the MNIST retention diagnostics in Figures 4 and 17. The comparison covers online SGD, task-boundary Hard Reset, and one-step Automatic Soft Reset. The protocols, observed task counts, and departures from the paper are recorded below. [Primary paper and appendix](https://papers.neurips.cc/paper_files/paper/2024/file/978cc34c539fd26f0e8afb7e3905f34a-Paper-Conference.pdf)

## Experimental protocol

| Setting | Permuted MNIST | Random-label MNIST |
|---|---|---|
| Source images | Fixed set of 10,000, intensity divided by 255 | Same |
| Task change | New pixel permutation shared by every image | New target for every image, held fixed within the task |
| Representation | Flattened 28 × 28 | Flattened 24 × 24 random crop |
| Published run length | 200 tasks × 1 epoch | 200 tasks × 400 epochs |
| Batch size | 16 | 128 |
| Batches per task | 625 | 31,600 at 400 epochs |
| Backbone | Four 256-unit ReLU hidden layers | Same |

Within each seed, all arms start from identical model parameters and see the same batches. Batch order is shuffled within each epoch. Per-task accuracy is the arithmetic mean of batch accuracies, including the final short batch with equal weight. Each prediction is scored before training on that batch. The run log also records the sum of batch errors \(1-a_t\), the paper’s sweep criterion. These are online training-stream measurements.

- **Online SGD.** Cross-entropy and one vanilla SGD update per batch.
- **Hard Reset.** The same SGD update, with all parameters restored to the run’s initial weights before the first prediction of each new task. This arm receives task boundaries.
- **Soft Reset.** The model first predicts with its incoming weights. Each weight tensor and bias tensor receives its own retention value. Starting from unit retention, one gradient step on the predictive cross-entropy of one sampled parameter vector estimates retention. We project the result onto \([0,1]\). For each tensor, retention \(\gamma\) interpolates the weights toward the fixed initial weights. The gradient is evaluated at that interpolated point, with the base rate multiplied by \(\gamma^2+(1-\gamma^2)/s^2\). The estimator receives the current labeled batch and uses no task ID.

### Implementation choices and deviations

- The inherited configuration uses the official MNIST test split as the **training stream**, since it supplies exactly 10,000 images. Appendix H.1 specifies the subset size and leaves the split unspecified. The reported accuracy therefore describes online adaptation on that stream.
- Permuted MNIST uses the full image and permutes task 1 as well. Random-label MNIST uses independently drawn uniform labels, with one crop per image held fixed throughout each run. Appendix H.1 describes random crops and uses permutation language for labels, while Section 5 describes random choice. The runner supports redrawn crops and permuted labels for sensitivity checks.
- The base rate is 0.1 in the main comparisons. The initial Soft Reset settings are \(s=0.6\) and retention rate \(0.1\), both within the paper’s search ranges. These results use a fixed configuration. We ran a separate short calibration on seed 3 where possible, and report it independently from the main seeds.
- The predictive perturbation is Gaussian with per-coordinate prior standard deviation \(0.1/\sqrt{256}=0.00625\), following the width scaling in Appendix H.1. The loss is the mean over the batch, which changes the scale of the retention gradient relative to a summed log-likelihood. The projection, loss reduction, and fixed initialization for Hard Reset are explicit implementation choices.
- The plots use one-based task numbers and show the matched prefix shared by all included arms and seeds. With multiple seeds, shading represents one sample standard deviation. Retention minima are recorded for every tensor over all batches of each completed task. With boundary logging enabled, the runner also saves the first and last 32 retention vectors of each task.

## Results

<!-- phase1-coverage:start -->
### Full-protocol runs

Each cell shows the number of completed tasks. These runs use the original fixed-crop protocol, SGD rate 0.1, and Soft Reset with s = 0.6 and retention rate 0.1.

#### Permuted MNIST

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Online SGD | 200/200 | 200/200 | 200/200 |
| Hard Reset | 200/200 | 200/200 | 200/200 |
| Soft Reset | 200/200 | 200/200 | 200/200 |

Matched comparison over 200 tasks for seeds 0, 1, 2.

| Method | Mean online accuracy | Sample SD across seeds |
|---|---:|---:|
| Online SGD | 82.25% | 0.11 pp |
| Hard Reset | 59.18% | 0.51 pp |
| Soft Reset | 82.04% | 0.09 pp |

[Accuracy curves](../results/figures/phase1/permuted-mnist-accuracy.png) · [Retention diagnostics](../results/figures/phase1/permuted-mnist-retention.png)

#### Random-label MNIST on CPU

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Online SGD | 140/200 | 0/200 | 0/200 |
| Hard Reset | 138/200 | 0/200 | 0/200 |
| Soft Reset | 15/200 | 0/200 | 0/200 |

Matched comparison over 15 tasks for seed 0.

| Method | Mean online accuracy | Sample SD across seeds |
|---|---:|---:|
| Online SGD | 39.05% | — |
| Hard Reset | 81.74% | — |
| Soft Reset | 60.85% | — |

[Accuracy curves](../results/figures/phase1/random-label-mnist-accuracy.png) · [Retention diagnostics](../results/figures/phase1/random-label-mnist-retention.png)

#### Random-label MNIST on CUDA

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Online SGD | 200/200 | 200/200 | 200/200 |
| Hard Reset | 200/200 | 200/200 | 200/200 |
| Soft Reset | 200/200 | 200/200 | 200/200 |

Matched comparison over 200 tasks for seeds 0, 1, 2.

| Method | Mean online accuracy | Sample SD across seeds |
|---|---:|---:|
| Online SGD | 12.81% | 0.44 pp |
| Hard Reset | 81.72% | 0.11 pp |
| Soft Reset | 64.68% | 3.13 pp |

[Accuracy curves](../results/figures/phase1/random-label-cuda-accuracy.png) · [Retention diagnostics](../results/figures/phase1/random-label-cuda-retention.png)

All full-protocol runs are complete.

<!-- phase1-coverage:end -->

### Initial Permuted MNIST runs

The table compares the first **42 tasks** across all three seeds. Values average task accuracies within each seed before aggregating across seeds. The final column gives the number of tasks captured for seeds 0, 1, and 2 out of the 200 tasks in the paper.

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD, percentage points | Tasks captured |
|---|---:|---:|---:|---:|---|
| Online SGD | 84.38% | 84.49% | 84.41% | 84.43 ± 0.06 | 200 / 200 / 200 |
| Hard Reset | 59.18% | 58.87% | 59.36% | 59.14 ± 0.25 | 200 / 200 / 200 |
| Soft Reset | 81.43% | 81.02% | 81.15% | 81.20 ± 0.21 | 42 / 43 / 43 |

| Full 200-task baseline | Online SGD | Hard Reset |
|---|---:|---:|
| Seed 0 | 82.34% | 59.11% |
| Seed 1 | 82.13% | 58.72% |
| Seed 2 | 82.29% | 59.72% |

[Per-task curves](../results/figures/phase1/permuted-mnist-accuracy.png) · [Run records](../results/phase1/permuted-mnist/)

At the main settings, Soft Reset improves over Hard Reset and remains below online SGD on the matched prefix. Figure 2 reports Soft Reset above both methods at late tasks. The 200-task comparison with tuned rates is required to assess that ordering. The Hard Reset scores also warrant checking the reset initialization and data protocol against the original implementation.

| Seed 3 calibration, first 10 tasks | Mean online accuracy |
|---|---:|
| Hard Reset, learning rate=0.5 | 59.53% |
| Hard Reset, learning rate=0.1 | 60.93% |
| Soft Reset, s=0.3, retention rate=0.01 | 83.28% |
| Soft Reset, s=0.3, retention rate=0.1 | 75.13% |
| Soft Reset, s=0.3, retention rate=0.5 | 41.97% |
| Soft Reset, s=0.6, retention rate=0.01 | 83.31% |
| Soft Reset, s=0.6, retention rate=0.1 | 79.03% |
| Online SGD, learning rate=0.1 | 83.42% |

The seed 0 check at s=0.3 and retention rate 0.01 reached 83.96% over 15 captured tasks. Seed 0 SGD reached 84.26% over the same tasks.

### Initial random-label MNIST runs

The two-epoch run checks prediction, updates, resets, and logging through four task switches. The 400-epoch prefix preserves the task duration stated in Appendix H.1.

| Method | 5 tasks × 2 epochs | 2 tasks × 20 epochs | First task, 400 epochs | 400-epoch tasks captured |
|---|---:|---:|---:|---:|
| Online SGD | 10.04% | 11.27% | 81.54% | 3 / 3 |
| Hard Reset | 9.98% | 10.75% | 81.54% | 3 / 3 |
| Soft Reset | 10.05% | 11.25% | 43.41% | 1 / 3 |

[Pipeline-check curves](../results/figures/phase1/random-label-smoke-accuracy.png) · [Retention during the 20-epoch run](../results/figures/phase1/random-label-20epochs-retention.png) · [400-epoch run records](../results/phase1/random-label-prefix/)

Appendix H.1 assigns 400 epochs to the data-efficient MNIST condition. The horizontal scale of Figure 17 is consistent with roughly 600,000 updates over 20 tasks at that duration. Section 5 also describes roughly 50% accuracy for a task learned from scratch in the data-efficient regime. The first-task mean online accuracy was **81.54%** with 400 epochs and fixed crops, and **17.45%** with 70 epochs and fixed crops. This shows substantial sensitivity to the training budget. The paper's from-scratch summary and the local average over updates may use different aggregation.

With 400 epochs and a fresh crop per presentation, the same first task gave **16.20%**. This changes crop policy alone and helps prioritize which protocol assumptions to resolve before the full sweep.

The 20-epoch Soft Reset run reached a minimum retention of 0.99860 across its parameter groups. This diagnostic reflects the shorter schedule.

Soft Reset's first 400-epoch task averaged **43.41%** and reached a minimum retention of 0.65093. This task precedes the first label switch and measures learning from initialization. The initial 400-epoch Soft Reset recording covered that first task.

### Initial run timings

At the recorded CPU timings, seed 0 SGD finished 200 Permuted MNIST tasks in 123.4 s and three 400-epoch random-label tasks in 156.7 s. Linear extrapolation gives roughly 2.9 hours per random-label SGD run before the Soft Reset estimator overhead. Timings were measured with concurrent processes, so the estimate is approximate.

The initial comparison covered the runs tabulated above. The full-protocol tables track the later runs at the same fixed hyperparameters. Calibration remains limited to the reported trials.

The first 400-epoch Soft Reset task took 12.2 minutes on CPU while the other jobs were running. Its run was stopped after saving task 1. The local runs establish a starting point for the full comparison on faster hardware.

### First full-duration label switch

At seed 0, with 400 epochs and fixed crops, the second task produced 92.10% mean online accuracy for SGD, 81.69% for Hard Reset, and 62.81% for Soft Reset. The second task is the first one after a label switch. Soft Reset's minimum retention across its parameter groups moved from 0.65093 on task 1 to 0.57810 on task 2. These values come from the default-rate CPU run and describe one seed.

### CUDA follow-up on Télécom Paris Slurm

The environment job (1147193) and two-task CUDA smoke test (1147194) completed. The full random-label runs use Slurm array **1147197**. The array assigns the three methods to seeds 0, 1, and 2, allows four simultaneous runs, and keeps a checkpoint and a JSON record for every completed task. The cluster uses PyTorch 2.5.1 with CUDA 11.8 for P100 compatibility. The CUDA table reports these results separately from the macOS CPU runs.

The first full-length seed-0 task took 58.3 seconds for Hard Reset, 73.6 seconds for SGD, and 230.2 seconds for Soft Reset on the cluster. Estimating from that single task gives about 13 hours for one 200-task Soft Reset run. The array can run four jobs simultaneously, and shared-node throughput and queue wait can change the total time.

The run directory on the gateway is ~/phase1-adam-20261211. The local report mirror imports task results while the SSH control connection is available. Remote jobs continue during an SSH disconnection.

~~~sh
squeue -j 1147197
sacct -j 1147197 -X -o JobID,State,Elapsed,ExitCode
~~~

## Reproduce the runs

From the repository root, install the locked environment and download MNIST. The archived runs used macOS ARM64, Python 3.11.5, PyTorch 2.15.0, torchvision 0.29.2, CPU, and one PyTorch intra-op thread per process.

~~~sh
uv sync --locked
uv run python scripts/prepare_data.py --config configs/permuted_mnist.yaml
uv run pytest -q
~~~

Run the three methods on the two published schedules. Use a fresh output directory for each rerun. Individual commands can be distributed across devices by keeping a distinct output path per method and seed. The runner accepts `--device cuda` on a CUDA-enabled host.

~~~sh
for benchmark in permuted_mnist random_label_mnist; do
  for seed in 0 1 2; do
    for method in sgd hard-reset soft-reset; do
      uv run python scripts/run_phase1.py "$benchmark" "$method" \
        --seed "$seed" --lr 0.1 --s 0.6 --retention-lr 0.1 \
        --output "results/rerun/$benchmark/$method-$seed.json"
    done
  done
done
~~~

The following commands reproduce the 400-epoch random-label prefix, the shorter pipeline checks, and the 70-epoch sensitivity condition. The 400-epoch prefix retains the paper’s task duration.

~~~sh
for method in sgd hard-reset soft-reset; do
  uv run python scripts/run_phase1.py random_label_mnist "$method" \
    --seed 0 --tasks 3 --output "results/rerun/random-label-prefix/$method-0.json"
  uv run python scripts/run_phase1.py random_label_mnist "$method" \
    --seed 0 --tasks 5 --epochs 2 --output "results/rerun/random-label-smoke/$method-0.json"
  uv run python scripts/run_phase1.py random_label_mnist "$method" \
    --seed 0 --tasks 2 --epochs 20 --output "results/rerun/random-label-20epochs/$method-0.json"
done

uv run python scripts/run_phase1.py random_label_mnist sgd \
  --seed 0 --tasks 1 --epochs 70 --output results/rerun/sgd-70-0.json
uv run python scripts/run_phase1.py random_label_mnist sgd \
  --seed 0 --tasks 1 --crop-mode redraw --output results/rerun/sgd-redraw-0.json
~~~

The calibration used a separate seed and a 10-task budget. This command covers
the tested Soft Reset settings and can continue through the rest of the small grid.

~~~sh
for s in 0.3 0.6 0.9; do
  for rate in 0.01 0.1 0.5; do
    uv run python scripts/run_phase1.py permuted_mnist soft-reset \
      --seed 3 --tasks 10 --s "$s" --retention-lr "$rate" --boundary-batches 0 \
      --output "results/rerun/calibration/s-$s-rate-$rate.json"
  done
done
uv run python scripts/run_phase1.py permuted_mnist hard-reset \
  --seed 3 --tasks 10 --lr 0.5 --output results/rerun/calibration/hard-alpha0.5.json
uv run python scripts/run_phase1.py permuted_mnist soft-reset \
  --seed 0 --tasks 15 --s 0.3 --retention-lr 0.01 --boundary-batches 0 \
  --output results/rerun/permuted-candidate/soft-reset-0.json
~~~

Regenerate the archived figures from the JSON logs supplied with the report.

~~~sh
uv run python scripts/plot_phase1.py results/phase1/permuted-mnist results/figures/phase1 --retention
uv run python scripts/plot_phase1.py results/phase1/random-label-smoke results/figures/phase1 --retention
uv run python scripts/plot_phase1.py results/phase1/random-label-20epochs results/figures/phase1 --retention
~~~

The runner replaces its JSON atomically after each completed task. A log with an in-progress status was captured before the configured task count was reached. Pass an explicit checkpoint path with the same command to save and resume at task boundaries. Runs without checkpoints use a fresh output path and start from initialization. The three optimizer tests check equivalence to SGD at unit retention, the update at a known retention value, and the estimator against finite differences.
