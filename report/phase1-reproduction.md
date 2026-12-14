# Phase I: Soft Reset on the MNIST benchmarks

Reproduction of the permuted MNIST and random-label MNIST panels of Fig. 2 in Galashov et al. (NeurIPS 2024, [arXiv:2411.04034](https://arxiv.org/abs/2411.04034)), with three methods: Online SGD, Hard Reset and Soft Reset (one update of $\gamma_t$ per batch).

## Protocol

| | Permuted MNIST | Random-label MNIST |
|---|---|---|
| Images | 10,000, the same for all the tasks | same |
| What changes at each task | order of the pixels | label of every image |
| Input | 28 × 28, flattened | 24 × 24 crop, flattened |
| Length | 200 tasks × 1 epoch | 200 tasks × 400 epochs (too long, see below) |
| Batch size | 16 (625 batches per task) | 128 (31,600 batches per task) |
| Network | MLP, 4 hidden layers of 256, ReLU | same |

For a given seed, the methods start from the same parameters and see the same batches. Each batch is predicted before it is used for training. $\mathcal{A}_t$ is the mean accuracy over the batches of task $t$ (Eq. 25).

- **Online SGD:** one SGD step per batch, never reset.
- **Hard Reset:** same, but restarted from the initial parameters at each task. It is told when the task changes.
- **Soft Reset:** Algorithm 1 with one gradient step on $\gamma_t$ and one Monte Carlo sample. One $\gamma_t$ per weight matrix and per bias vector. It is not told when the task changes.

### Our choices where the paper is silent or ambiguous

- The 10,000 images are the MNIST test split.
- Random labels are drawn uniformly and independently. Each image keeps the same crop during the whole run.
- The network has the default initialisation of PyTorch.
- The learning rate is 0.1, the best value for most methods according to App. D.1.
- Soft Reset uses $s = 0.6$ and a learning rate of 0.1 for $\gamma_t$. Both are in the search ranges of the paper, but **were not tuned**: the paper selects them with a sweep.
- The prior standard deviation is $0.1 / \sqrt{256}$ (App. D.1, $p = 0.1$), and the loss is averaged over the batch.
- Hard Reset always returns to the same initial parameters.

## Results

200 tasks, mean ± standard deviation over seeds 0, 1 and 2. The values of the paper were read on Fig. 2, so they are approximate.

### Permuted MNIST

| Method | All tasks | Last 50 tasks | Paper, last tasks |
|---|---:|---:|---:|
| Online SGD | 82.3 ± 0.1 % | 80.7 % | ≈ 77 % |
| Hard Reset | 59.2 ± 0.5 % | 59.2 % | ≈ 72 % |
| Soft Reset | 82.0 ± 0.1 % | 82.3 % | ≈ 82 % |

![Permuted MNIST](../results/figures/phase1/permuted-mnist-accuracy.png)

### Random-label MNIST, 400 epochs per task

| Method | All tasks | Last 50 tasks |
|---|---:|---:|
| Online SGD | 12.8 ± 0.4 % | 10.3 % |
| Hard Reset | 81.7 ± 0.1 % | 81.7 % |
| Soft Reset | 64.7 ± 3.1 % | 65.2 % |

![Random-label MNIST](../results/figures/phase1/random-label-mnist-400epochs-accuracy.png)

**These runs are not comparable with Fig. 2**, which most likely uses 70 epochs per task (next section).

## Comparison with the paper

**Reproduced**

- Online SGD loses its plasticity: slowly on permuted MNIST, and down to chance level (10 %) from task 9 on random labels.
- Soft Reset stays stable on both benchmarks. On permuted MNIST, it ends at the level of the paper.
- Soft Reset detects the task changes: on random-label MNIST, the weights are reset by about 20 % on the first batch of a new task, then by about 1 % or less after ten batches (notebook 02, section 7.2).

**Different on permuted MNIST**

- Soft Reset only overtakes online SGD around task 100, and their averages over the 200 tasks are nearly equal. In the paper, Soft Reset is above online SGD for most of the run.
- Hard Reset is about 13 points below the paper.

### Number of epochs of the random-label benchmarks

App. D.1 gives 400 epochs per task for MNIST ("data efficient") and 70 for CIFAR-10 ("memorization"). Fig. 4 shows the opposite. It covers 20 tasks of each benchmark, with 79 batches per epoch:

| | Steps for 20 tasks in Fig. 4 | Epochs per task |
|---|---:|---:|
| MNIST | about 110,000 | 70 (20 × 5,530 = 110,600) |
| CIFAR-10 | about 630,000 | 400 (20 × 31,600 = 632,000) |

Sec. 5 also calls CIFAR-10 "long duration" and MNIST "shorter". Fig. 17, captioned MNIST, goes up to about 630,000 steps, but it seems to be a copy of the CIFAR-10 figure (Fig. 18): its axis is labelled CIFAR-10. The configs now use 70 epochs for MNIST and 400 for CIFAR-10.

This explains the high level of Hard Reset in our runs. From scratch (seed 0), the network knows all the labels after about 110 epochs, then stays at 100 % for the other 290:

| Epoch | Accuracy of the epoch | Average since the start of the task |
|---:|---:|---:|
| 70 | 38 % | 17 % |
| 100 | 86 % | 30 % |
| 110 | 99 % | 36 % |
| 400 | 100 % | 82 % |

### Initialisation

With 70 epochs, the default initialisation of PyTorch learns too slowly. The paper does not give its initialisation. The LeCun initialisation, common in JAX, is closer on the random-label benchmarks. Accuracy on one task from scratch, learning rate 0.1:

| Benchmark | PyTorch | LeCun | Paper, Hard Reset |
|---|---:|---:|---:|
| Random-label MNIST, 70 epochs (3 seeds) | 16.7 % | 54.3 % | ≈ 44 % ("50 %" from scratch in Sec. 5) |
| Random-label CIFAR-10, 400 epochs (3 seeds) | 61.4 % | 75.5 % for one seed, **diverged for the other two** | ≈ 77 % |

This is a hypothesis, not a confirmed setting: on permuted MNIST, the LeCun initialisation gave 82 % from scratch in a short trial, above the paper (≈ 72 %). On CIFAR-10, it also needs a smaller learning rate or another change to be stable. It is available with `init: lecun`, and the default stays `pytorch_default`.

The next step is to run the three methods on random-label MNIST with 70 epochs and both initialisations. Until then, we do not know whether Soft Reset is better than Hard Reset, as in the paper.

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
python scripts/run_phase1.py random_label_mnist soft-reset --epochs 400 --seed 0 --device cuda  # runs above
python scripts/run_phase1.py random_label_mnist soft-reset --init lecun --seed 0 --device cuda  # next runs, 70 epochs
```

The methods are `sgd`, `hard-reset` and `soft-reset`. The figures are drawn in `notebooks/02-plasticity-experiments.ipynb`, section 7.

- Permuted MNIST ran on a CPU (macOS, PyTorch 2.15.0).
- Random-label MNIST ran on the GPUs of Télécom Paris (PyTorch 2.5.1, CUDA 11.8): 2 to 4 hours per run for Online SGD and Hard Reset, 9 to 16 hours for Soft Reset.
- The short trials behind the table of the Soft Reset parameters are in the git history, in `results/phase1` at commit `776ce42`.
