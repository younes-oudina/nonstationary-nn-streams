"""Plot matched Phase I accuracy curves and the Soft Reset retention diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

METHODS = {"sgd": "Online SGD", "hard-reset": "Hard Reset", "soft-reset": "Soft Reset"}
COLORS = {"sgd": "#a73f40", "hard-reset": "#c17929", "soft-reset": "#246a94"}
BENCHMARK_NAMES = {
    "permuted_mnist": "Permuted MNIST",
    "random_label_mnist": "Random-label MNIST",
}


def matched_runs(directory: Path) -> tuple[dict, list[int], int]:
    runs = {method: {} for method in METHODS}
    signature = None
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        data_config = record["config"]["data"]
        stream_config = dict(record["config"]["stream"])
        del stream_config["num_tasks"]
        model_config = record["config"]["model"]
        candidate = (record["benchmark"], data_config, stream_config, model_config)
        if signature is not None and candidate != signature:
            raise ValueError(f"{path}: benchmark, data, stream, or model config differs")
        signature = candidate
        method_runs = runs[record["method"]]
        seed = record["seed"]
        if seed in method_runs:
            raise ValueError(f"{path}: duplicate method and seed")
        method_runs[seed] = record
    seeds = sorted(set.intersection(*(set(arm) for arm in runs.values())))
    if not seeds:
        raise ValueError("need a common seed across SGD, Hard Reset and Soft Reset")
    count = min(len(arm[seed]["tasks"]) for arm in runs.values() for seed in seeds)
    if not count:
        raise ValueError("each included run must have reached one common task")
    return runs, seeds, count


def plot_accuracy(runs: dict, seeds: list[int], count: int, output: Path) -> None:
    example = runs["sgd"][seeds[0]]
    benchmark = BENCHMARK_NAMES[example["benchmark"]]
    tasks = np.arange(1, count + 1)
    fig = Figure(figsize=(7, 3.8), layout="constrained")
    axis = fig.subplots()
    for method, name in METHODS.items():
        values = np.array([
            [row["online_accuracy"] for row in runs[method][seed]["tasks"][:count]]
            for seed in seeds
        ]) * 100
        mean = values.mean(axis=0)
        axis.plot(tasks, mean, marker="o" if count < 10 else None,
                  color=COLORS[method], label=name)
        if len(seeds) > 1:
            sd = values.std(axis=0, ddof=1)
            axis.fill_between(tasks, mean - sd, mean + sd, color=COLORS[method], alpha=0.15)
    seed_label = "seed" if len(seeds) == 1 else "seeds"
    axis.set(title=f"{benchmark} · {count} tasks shown · {len(seeds)} {seed_label}",
             xlabel="Task", ylabel="Mean online accuracy (%)")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if benchmark == "Random-label MNIST":
        axis.axhline(10, color="0.5", linestyle=":", linewidth=1)
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    fig.savefig(output, dpi=180)


def plot_retention(record: dict, count: int, output: Path) -> None:
    rows = record["tasks"][:count]
    names = record["soft_reset"]["parameter_names"]
    windows = [row for row in rows if "retention_boundary" in row]
    fig = Figure(figsize=(9, 3.6), layout="constrained")
    axes = fig.subplots(1, 2 if windows else 1)
    axis = np.atleast_1d(axes)[0]
    minimum = np.array([row["retention_min"] for row in rows]).min(axis=0)
    axis.bar(np.arange(len(names)), minimum, color="#246a94")
    axis.set(title="Minimum over captured tasks", xlabel="Parameter tensor", ylabel="Retention γ",
             ylim=(0, 1.03), xticks=np.arange(len(names)),
             xticklabels=[name.removeprefix("layers.") for name in names])
    axis.tick_params(axis="x", rotation=65, labelsize=8)
    if windows:
        axis = axes[1]
        width = record["soft_reset"]["boundary_batches"]
        for row in windows[1:]:
            samples = row["retention_boundary"]
            belonging = [k for k, batch in enumerate(samples["batch"]) if batch < width]
            if belonging:
                values = np.array(samples["values"])
                axis.plot([samples["batch"][k] + 1 for k in belonging],
                          1 - values[belonging, 0],
                          label=f"Task {row['task'] + 1}")
        axis.set(title=f"After a task switch · {names[0]}", xlabel="Batch in new task",
                 ylabel="Reset strength (1 − γ)")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if axis.lines and len(axis.lines) <= 8:
            axis.legend(frameon=False, fontsize=8)
    name = BENCHMARK_NAMES[record["benchmark"]]
    fig.suptitle(f"{name} · Soft Reset · seed {record['seed']}")
    fig.savefig(output, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("figure_directory", type=Path)
    parser.add_argument("--retention", action="store_true")
    args = parser.parse_args()
    runs, seeds, count = matched_runs(args.run_directory)
    args.figure_directory.mkdir(parents=True, exist_ok=True)
    name = args.run_directory.name
    plot_accuracy(runs, seeds, count, args.figure_directory / f"{name}-accuracy.png")
    if args.retention:
        plot_retention(runs["soft-reset"][seeds[0]], count,
                       args.figure_directory / f"{name}-retention.png")


if __name__ == "__main__":
    main()
