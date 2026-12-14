# Phase I: Soft Reset on the MNIST benchmarks

Reproduction of the permuted MNIST and random-label MNIST panels of Fig. 2 in Galashov et al. (NeurIPS 2024, [arXiv:2411.04034](https://arxiv.org/abs/2411.04034)), with three methods: Online SGD, Hard Reset and Soft Reset (one update of $\gamma_t$ per batch).

## Protocol

| | Permuted MNIST | Random-label MNIST |
|---|---|---|
| Images | 10,000, the same for all the tasks | same |
| What changes at each task | order of the pixels | label of every image |
| Input | 28 × 28, flattened | 24 × 24 crop, flattened |
| Length | 200 tasks × 1 epoch | 200 tasks × 400 epochs |
| Batch size | 16 (625 batches per task) | 128 (31,600 batches per task) |
| Network | MLP, 4 hidden layers of 256, ReLU | same |

For a given seed, the methods start from the same parameters and see the same batches. Each batch is predicted before it is used for training. $\mathcal{A}_t$ is the mean accuracy over the batches of task $t$ (Eq. 25).

- **Online SGD:** one SGD step per batch, never reset.
- **Hard Reset:** same, but restarted from the initial parameters at each task. It is told when the task changes.
- **Soft Reset:** Algorithm 1 with one gradient step on $\gamma_t$ and one Monte Carlo sample. One $\gamma_t$ per weight matrix and per bias vector. It is not told when the task changes.

### Our choices where the paper is silent or ambiguous

- The 10,000 images are the MNIST test split.
- Random labels are drawn uniformly and independently. Each image keeps the same crop during the whole run.
- The learning rate is 0.1, the best value for most methods according to App. D.1.
- Soft Reset uses $s = 0.6$ and a learning rate of 0.1 for $\gamma_t$. Both are in the search ranges of the paper, but **were not tuned**: the paper selects them with a sweep.
- The prior standard deviation is $0.1 / \sqrt{256}$ (App. D.1, $p = 0.1$), and the loss is averaged over the batch.
- Hard Reset always returns to the same initial parameters.

## Results

200 tasks, mean ± standard deviation over seeds 0, 1 and 2. The last column was read on Fig. 2, so it is approximate.

### Permuted MNIST

| Method | All tasks | Last 50 tasks | Paper, last tasks |
|---|---:|---:|---:|
| Online SGD | 82.3 ± 0.1 % | 80.7 % | ≈ 77 % |
| Hard Reset | 59.2 ± 0.5 % | 59.2 % | ≈ 72 % |
| Soft Reset | 82.0 ± 0.1 % | 82.3 % | ≈ 82 % |

![Permuted MNIST](../results/figures/phase1/permuted-mnist-accuracy.png)

### Random-label MNIST

| Method | All tasks | Last 50 tasks | Paper, last tasks |
|---|---:|---:|---:|
| Online SGD | 12.8 ± 0.4 % | 10.3 % | ≈ 10 % |
| Hard Reset | 81.7 ± 0.1 % | 81.7 % | ≈ 44 % |
| Soft Reset | 64.7 ± 3.1 % | 65.2 % | ≈ 60 % |

![Random-label MNIST](../results/figures/phase1/random-label-cuda-accuracy.png)

## Comparison with the paper

**Reproduced**

- Online SGD loses its plasticity: slowly on permuted MNIST, and down to chance level (10 %) from task 9 on random labels.
- Soft Reset stays stable on both benchmarks, at about the level of the paper.
- Soft Reset detects the task changes: on random-label MNIST, the weights are reset by about 20 % on the first batch of a new task, then by less than 1 % after about ten batches (notebook 02, section 7.2).

**Different**

- **On random-label MNIST, Hard Reset is better than Soft Reset (82 % against 65 %). The paper finds the opposite.** The gap comes from Hard Reset, which is much higher than in the paper, while Soft Reset is close to it.
- On permuted MNIST, Soft Reset only overtakes online SGD around task 100, and their averages over the 200 tasks are nearly equal. In the paper, Soft Reset is above online SGD for most of the run.
- On permuted MNIST, Hard Reset is about 13 points below the paper.

Hard Reset only measures how well the network learns one task from scratch, so it depends directly on the protocol. On the first task of random-label MNIST (seed 0, online SGD):

| Epochs | Crop | Accuracy on the first task |
|---:|---|---:|
| 400 | one per image (our choice) | 81.5 % |
| 70 | one per image | 17.4 % |
| 400 | new one at each step | 16.2 % |

The paper reports about 50 % from scratch in this regime (Sec. 5), between these values. The exact protocol behind Fig. 2 is therefore still unknown to us, and the ranking of Hard Reset and Soft Reset may depend on it.

## Effect of the Soft Reset parameters

Permuted MNIST, first 10 tasks, seed 3:

| Method | Accuracy |
|---|---:|
| Online SGD, learning rate 0.1 | 83.4 % |
| Hard Reset, learning rate 0.1 | 60.9 % |
| Hard Reset, learning rate 0.5 | 59.5 % |
| Soft Reset, $s = 0.3$, rate of $\gamma_t$ 0.01 | 83.3 % |
| Soft Reset, $s = 0.3$, rate of $\gamma_t$ 0.1 | 75.1 % |
| Soft Reset, $s = 0.3$, rate of $\gamma_t$ 0.5 | 42.0 % |
| Soft Reset, $s = 0.6$, rate of $\gamma_t$ 0.01 | 83.3 % |
| Soft Reset, $s = 0.6$, rate of $\gamma_t$ 0.1 (main runs) | 79.0 % |
| Soft Reset, $s = 0.6$, rate of $\gamma_t$ 0.5 | 63.5 % (stopped after 5 tasks) |

A rate of 0.01 is better over these 10 tasks. It was not tested over 200 tasks, so we do not know whether it also prevents the loss of plasticity.

## Reproduce

```bash
python scripts/run_phase1.py permuted_mnist soft-reset --seed 0
python scripts/run_phase1.py random_label_mnist soft-reset --seed 0 --device cuda
```

The methods are `sgd`, `hard-reset` and `soft-reset`. The figures are drawn in `notebooks/02-plasticity-experiments.ipynb`, section 7.

- Permuted MNIST ran on a CPU (macOS, PyTorch 2.15.0).
- Random-label MNIST ran on the GPUs of Télécom Paris (PyTorch 2.5.1, CUDA 11.8): 2 to 4 hours per run for Online SGD and Hard Reset, 9 to 16 hours for Soft Reset.
- The short trials behind the last two tables are in the git history, in `results/phase1` at commit `776ce42`.
