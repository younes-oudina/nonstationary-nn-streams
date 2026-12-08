# nonstationary-nn-streams

Reproduction and extension of **Soft Resets** — an online learning method that fights *loss of plasticity* in neural networks trained on non-stationary data streams, by modelling parameter drift with an Ornstein-Uhlenbeck process whose drift parameter $\gamma_t$ is learned online.

Research project — *Data Stream Processing*, M2 Data Science, Institut Polytechnique de Paris (2026-2027).

## Reference paper

> A. Galashov, M. K. Titsias, A. György, C. Lyle, R. Pascanu, Y. W. Teh, M. Sahani.
> **Non-Stationary Learning of Neural Networks with Automatic Soft Parameter Reset.**
> *NeurIPS 2024.* [arXiv:2411.04034](https://arxiv.org/abs/2411.04034)

```bibtex
@inproceedings{galashov2024softresets,
  title     = {Non-Stationary Learning of Neural Networks with Automatic Soft Parameter Reset},
  author    = {Galashov, Alexandre and Titsias, Michalis K. and Gy{\"o}rgy, Andr{\'a}s and Lyle, Clare and Pascanu, Razvan and Teh, Yee Whye and Sahani, Maneesh},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
```

The official code was not released by the authors (IP constraints). Everything in this repository is an independent re-implementation in PyTorch.

## Scope

| Benchmark | Non-stationarity | Paper ref. |
|---|---|---|
| Random-label MNIST (data-efficient) | labels re-drawn at each task | Fig. 2, App. D.1 |
| Random-label CIFAR-10 (memorization) | labels re-drawn at each task | Fig. 2, App. D.1 |
| Permuted MNIST | pixel permutation per task | Fig. 2, App. D.1 |
| Permuted-patch MNIST | patch permutation per task | Fig. 5a, App. H.3 |
| Partially random-label MNIST | 20/40/60 % random labels | Fig. 5b-c, App. D.2 |

Methods: Online SGD, Hard Reset, L2 Init, Shrink & Perturb, Soft Reset (+ proximal and Bayesian variants).

## Repository structure

```
configs/        experiment configs (one YAML per benchmark)
src/softresets/ package: data streams, models, methods, metrics
scripts/        entry points (data preparation, training)
notebooks/      exploration and figures
tests/          sanity checks on the task streams
report/         scientific report (LaTeX)
```

## Installation

Environment managed with [uv](https://docs.astral.sh/uv/).

```bash
cd nonstationary-nn-streams
uv sync                       # creates .venv and installs deps + dev group
source .venv/bin/activate     # activate the environment
```

## Data

All the benchmarks are task streams built from a config and a seed. Only the raw images are stored on disk (`data/`, ignored by git): the tasks (permutations, random labels, crops) are generated on the fly, so the same config and seed always give the same data.

### 1. Download the images

```bash
python scripts/prepare_data.py --config configs/permuted_mnist.yaml  # one benchmark
python scripts/prepare_data.py --all                                 # all of them
```

The script downloads MNIST and/or CIFAR-10 with `torchvision`, builds the streams and prints a summary. Options: `--seed` (default: first seed of the config) and `--root` (default: `data/`). This step is optional, since `build_stream` also downloads missing images.

### 2. Use a benchmark in a notebook

```python
from softresets.data import build_stream

stream = build_stream("configs/permuted_mnist.yaml", seed=0, device="cuda")  # or "cpu"

for task in stream:             # 200 tasks
    for x, y in task.batches():  # batches of the task, in order
        ...                      # predict, measure the accuracy, then update
```

| Config | Batch `x` | Extra arguments of `build_stream` |
|---|---|---|
| `permuted_mnist.yaml` | (16, 784) | none |
| `permuted_patch_mnist.yaml` | (16, 1, 28, 28) | `patch_size`: 1, 2, 4, 7 or 14 |
| `random_label_mnist.yaml` | (128, 576) | none |
| `random_label_cifar10.yaml` | (128, 2352) | none |
| `partial_random_label_mnist.yaml` | (128, 784) | `random_fraction`: 0.2, 0.4 or 0.6, and `epochs_per_task`: 30, 100 or 400 |

```python
stream = build_stream("configs/permuted_patch_mnist.yaml", patch_size=4)
stream = build_stream("configs/partial_random_label_mnist.yaml", random_fraction=0.4, epochs_per_task=100)
```

Useful attributes: `len(stream)`, `stream.steps_per_task`, `stream.task(k)` (task `k` alone), `task.task_id`, `task.y`. The last batch of an epoch can be smaller.

**Jupyter (local):** select the `.venv` created by `uv sync` as kernel.

**Google Colab:** run this cell first.

```python
!git clone -q https://github.com/younes-oudina/nonstationary-nn-streams.git
%cd nonstationary-nn-streams
import sys
sys.path.insert(0, "src")
```

### 3. Load its model and measure the accuracy

`build_model` reads the network in the same config; its input size follows the stream. `OnlineAccuracy` computes the metrics of the paper.

```python
from softresets.data import build_stream
from softresets.metrics import OnlineAccuracy
from softresets.models import build_model

config = "configs/permuted_mnist.yaml"
stream = build_stream(config, seed=0, device="cuda")  # or "cpu"
model = build_model(config, seed=0, device="cuda")

metric = OnlineAccuracy()
for task in stream:
    for x, y in task.batches():
        logits = model(x)
        metric.update(logits, y)  # before the update of the model
        ...                       # update the model
    metric.end_task()
```

| Benchmark | Network |
|---|---|
| Permuted patch MNIST | CNN: 4 convolutions (32, 32, 64, 64) + 2 fully-connected layers (256, 10); sizes assumed |
| All the others | MLP: 4 hidden layers of 256 |

| Metric | Code |
|---|---|
| Average online accuracy $\mathcal{A}_t$ of each task | `metric.per_task` (list), or the value returned by `metric.end_task()` |
| Average $\mathcal{A}_T$ over the tasks | `metric.average()` |
| Cumulative error, to select hyperparameters (lower is better) | `metric.cumulative_error()` |

A ready-made skeleton is in `notebooks/02-plasticity-experiments.ipynb`.

### 4. Change a parameter

Edit the YAML file in `configs/`. Comments give the source of each value (paper or assumption). For example, in `random_label_mnist.yaml`, `crop_mode: fixed` keeps one crop per image and `crop_mode: redraw` draws a new one at each step.

`data.split` is `test` by default: the 10,000 images of the test split are the fixed image set shared by every task. The streams are illustrated in `notebooks/01-benchmark-analysis.ipynb`.

## Status

The [Phase I reproduction log](report/phase1-reproduction.md) records the MNIST
protocol, captured results, and commands for the training and plotting scripts.

- [x] Plasticity task streams (MNIST / CIFAR-10)
- [x] Online SGD and Hard Reset for the Phase I MNIST experiments
- [x] One-step Soft Reset
- [ ] Reproduction of Fig. 2
- [ ] Limitations and extensions
- [ ] Report

## Authors

- Younes Oudina — M2 Data Science, Institut Polytechnique de Paris
- Adam Chgour — M2 Data Science, Institut Polytechnique de Paris
