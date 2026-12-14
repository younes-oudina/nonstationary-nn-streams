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
scripts/        entry points (data preparation, long runs)
notebooks/      exploration, experiments and figures
results/        saved runs (JSON) and figures
tests/          sanity checks
report/         reproduction notes and scientific report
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

### 3. Run a method

`build_model` reads the network in the same config; its input size follows the stream. `build_method` gives the method that trains it, and `OnlineAccuracy` computes the metrics of the paper.

```python
from softresets.data import build_stream
from softresets.metrics import OnlineAccuracy
from softresets.models import build_model
from softresets.optim import build_method

config = "configs/permuted_mnist.yaml"
stream = build_stream(config, seed=0, device="cuda")  # or "cpu"
model = build_model(config, seed=0, device="cuda")
method = build_method("soft-reset", config, model, seed=0)

metric = OnlineAccuracy()
for task in stream:
    method.start_task()
    for x, y in task.batches():
        logits = method.step(x, y)  # predict, then update the model
        metric.update(logits, y)
    metric.end_task()
```

| Method | Name | Knows the task boundaries |
|---|---|---|
| Online SGD | `sgd` | no |
| Hard Reset | `hard-reset` | yes |
| L2 Init | `l2-init` | no |
| Soft Reset (MLP only for now) | `soft-reset` | no |
| Soft Reset Proximal (MLP only for now) | `soft-reset-proximal` | no |

To add a method, write a class with `start_task` and `step` in `src/softresets/optim.py`.

| Benchmark | Network |
|---|---|
| Permuted patch MNIST | CNN: 4 convolutions (32, 32, 64, 64) + 2 fully-connected layers (256, 10); sizes assumed |
| All the others | MLP: 4 hidden layers of 256 |

| Metric | Code |
|---|---|
| Average online accuracy $\mathcal{A}_t$ of each task | `metric.per_task` (list), or the value returned by `metric.end_task()` |
| Average $\mathcal{A}_T$ over the tasks | `metric.average()` |
| Cumulative error, to select hyperparameters (lower is better) | `metric.cumulative_error()` |

The same loop is ready to use in `notebooks/02-plasticity-experiments.ipynb`. For the long runs, use the script. After an interruption, the same command resumes the run:

```bash
python scripts/run_phase1.py random_label_mnist soft-reset --init lecun --seed 0 --device cuda
```

`--init` is `pytorch_default` (default) or `lecun`. The script writes to `results/phase1/<benchmark>-<init>/`, which is followed by git. For a short trial, choose another file with `--output`, for instance `results/trial/sgd-0.json`: the other folders of `results/` are ignored by git.

### 4. Change a parameter

Edit the YAML file in `configs/`. Comments give the source of each value (paper or assumption). For example, in `random_label_mnist.yaml`, `crop_mode: fixed` keeps one crop per image and `crop_mode: redraw` draws a new one at each step. `init` is the initialisation of the network: `pytorch_default` or `lecun`.

`data.split` is `test` by default: the 10,000 images of the test split are the fixed image set shared by every task. The streams are illustrated in `notebooks/01-benchmark-analysis.ipynb`.

## Status

The results on permuted MNIST and random-label MNIST are in [report/phase1-reproduction.md](report/phase1-reproduction.md).

- [x] Plasticity task streams (MNIST / CIFAR-10)
- [x] Online SGD, Hard Reset, L2 Init, Soft Reset and Soft Reset Proximal
- [ ] Shrink & Perturb
- [x] Permuted MNIST of Fig. 2, with Online SGD, Hard Reset and Soft Reset
- [ ] Random-label MNIST of Fig. 2: see the TODO below
- [ ] Random-label CIFAR-10 of Fig. 2
- [ ] Limitations and extensions
- [ ] Report

### TODO (Adam): random-label MNIST

Goal: the same results as Fig. 2 of the paper, over 200 tasks and 3 seeds. The way to get there is free (initialisation, crop, Soft Reset parameters, ...), as long as the final settings are written in the config and the report.

| Method | Paper, last tasks (read on Fig. 2) |
|---|---:|
| Online SGD | ≈ 10 % |
| Hard Reset | ≈ 44 % |
| L2 Init | ≈ 47 % |
| Soft Reset | ≈ 60 % |

Soft Reset must be above Hard Reset. Starting point: 70 epochs per task (already in the config) and `--init lecun`, which gives 54 % from scratch. The first runs used 400 epochs, so they are not comparable: see the [report](report/phase1-reproduction.md).

1. The four methods (12 runs):

```bash
git switch main && git pull
for seed in 0 1 2; do
  for method in sgd hard-reset l2-init soft-reset; do
    python scripts/run_phase1.py random_label_mnist $method --init lecun --seed $seed --device cuda
  done
done
```

2. Two other settings of Soft Reset (6 runs), because the default one was still below Hard Reset in a short trial (5 tasks, 1 seed):

```bash
D=results/phase1/random_label_mnist-lecun
for seed in 0 1 2; do
  python scripts/run_phase1.py random_label_mnist soft-reset --init lecun --seed $seed --device cuda --retention-lr 0.01 --output $D-eta0.01/soft-reset-$seed.json
  python scripts/run_phase1.py random_label_mnist soft-reset --init lecun --seed $seed --device cuda --p 0.05 --output $D-p0.05/soft-reset-$seed.json
done
```

3. Separate run, after the others: Soft Reset Proximal (3 runs). It takes 10 steps on $\gamma$ and 10 on the parameters at each batch, so it is about 7 times slower than Soft Reset: probably 10 to 20 hours per run on a GPU. An interrupted run resumes with the same command. Paper: ≈ 78 % (Fig. 3).

```bash
for seed in 0 1 2; do
  python scripts/run_phase1.py random_label_mnist soft-reset-proximal --init lecun --seed $seed --device cuda
done
```

4. The runs are saved in `results/phase1/`. Push them at the end:

```bash
git add results/phase1
git commit -m "Add random-label MNIST results"
git pull --rebase && git push
```

## Authors

- Younes Oudina — M2 Data Science, Institut Polytechnique de Paris
- Adam Chgour — M2 Data Science, Institut Polytechnique de Paris
