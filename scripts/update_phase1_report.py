"""Refresh the Phase I report from task-level results without editing its narrative."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from plot_phase1 import BENCHMARK_NAMES, METHODS, plot_accuracy, plot_retention

START = "<!-- phase1-coverage:start -->"
END = "<!-- phase1-coverage:end -->"
SEEDS = (0, 1, 2)
TASKS = 200
EXPERIMENTS = {
    "permuted_mnist": "permuted-mnist",
    "random_label_mnist": "random-label-mnist",
}


def read_record(path, benchmark, method, seed):
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    identity = (record["benchmark"], record["method"], record["seed"])
    tasks = record["tasks"]
    if identity != (benchmark, method, seed):
        raise ValueError(f"{path}: wrong experiment identity")
    if record["config"]["stream"]["num_tasks"] != TASKS:
        raise ValueError(f"{path}: expected the 200-task schedule")
    if [row["task"] for row in tasks] != list(range(len(tasks))):
        raise ValueError(f"{path}: invalid task sequence")
    if (record["status"] == "complete") != (len(tasks) == TASKS):
        raise ValueError(f"{path}: task count disagrees with run status")
    return record


def replace_if_changed(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def collect(directory, benchmark, permuted_source):
    runs = {method: {} for method in METHODS}
    signature = None
    for method in METHODS:
        for seed in SEEDS:
            name = f"{method}-{seed}.json"
            path = directory / name
            record = read_record(path, benchmark, method, seed)
            if benchmark == "permuted_mnist" and method == "soft-reset" and permuted_source:
                extra_path = permuted_source / name
                extra = read_record(extra_path, benchmark, method, seed)
                if extra is not None and extra["status"] == "complete":
                    replace_if_changed(path, extra_path.read_bytes())
                    record = extra
            if record is None:
                continue
            config = record["config"]
            current = (config["data"], config["stream"], config["model"])
            if signature is not None and current != signature:
                raise ValueError(f"{path}: benchmark configuration differs from other runs")
            signature = current
            if record["tasks"]:
                runs[method][seed] = record
    return runs


def task_count(runs, method, seed):
    record = runs[method].get(seed)
    return len(record["tasks"]) if record is not None else 0


def summarize(benchmark, slug, runs, figures, label=""):
    rows = [f"#### {BENCHMARK_NAMES[benchmark]}{label}", "",
            "| Method | Seed 0 | Seed 1 | Seed 2 |",
            "|---|---:|---:|---:|"]
    for method, name in METHODS.items():
        counts = " | ".join(f"{task_count(runs, method, seed)}/{TASKS}" for seed in SEEDS)
        rows.append(f"| {name} | {counts} |")

    seeds = [seed for seed in SEEDS if all(task_count(runs, m, seed) for m in METHODS)]
    if not seeds:
        return rows
    count = min(task_count(runs, method, seed) for method in METHODS for seed in seeds)
    seed_name = "seed" if len(seeds) == 1 else "seeds"
    indexed_seeds = ", ".join(str(seed) for seed in seeds)
    rows.extend(["", f"Matched comparison over {count} tasks for {seed_name} {indexed_seeds}.", "",
                 "| Method | Mean online accuracy | Sample SD across seeds |",
                 "|---|---:|---:|"])
    for method, name in METHODS.items():
        averages = [
            100 * statistics.mean(r["online_accuracy"] for r in runs[method][seed]["tasks"][:count])
            for seed in seeds
        ]
        std = f"{statistics.stdev(averages):.2f} pp" if len(averages) > 1 else "—"
        rows.append(f"| {name} | {statistics.mean(averages):.2f}% | {std} |")
    # Render only when the comparison's task horizon changes.
    figure_key = figures.parents[1] / "phase1-execution" / f"{slug}-figure-tasks"
    figure_key.parent.mkdir(exist_ok=True)
    key = f"{seeds}:{count}"
    accuracy = figures / f"{slug}-accuracy.png"
    retention = figures / f"{slug}-retention.png"
    if not accuracy.exists() or not figure_key.exists() or figure_key.read_text() != key:
        plot_accuracy(runs, seeds, count, accuracy)
        if benchmark == "permuted_mnist" or count >= 2:
            plot_retention(runs["soft-reset"][seeds[0]], min(count, 20) if slug.startswith("random") else count,
                           retention)
        figure_key.write_text(key)
    rows.extend(["", f"[Accuracy curves](../results/figures/phase1/{accuracy.name})"])
    if retention.is_file():
        rows[-1] += f" · [Retention diagnostics](../results/figures/phase1/{retention.name})"
    return rows


def refresh(root, permuted_source):
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=root, text=True
    ).strip()
    if branch != "Adam":
        return False

    report = root / "report/phase1-reproduction.md"
    original = report.read_text()
    before, remainder = original.split(START, 1)
    _, after = remainder.split(END, 1)
    figures = root / "results/figures/phase1"
    result_root = root / "results/phase1"
    body = ["", "### Full-protocol runs", "",
            "Each cell shows the number of completed tasks. "
            "These runs use the original fixed-crop protocol, SGD rate 0.1, "
            "and Soft Reset with s = 0.6 and retention rate 0.1."]
    completed = set()
    for benchmark, slug in EXPERIMENTS.items():
        runs = collect(result_root / slug, benchmark, permuted_source)
        label = " on CPU" if benchmark == "random_label_mnist" else ""
        body.extend(["", *summarize(benchmark, slug, runs, figures, label)])
        if all(task_count(runs, method, seed) == TASKS for method in METHODS for seed in SEEDS):
            completed.add(benchmark)
    cuda = result_root / "random-label-cuda"
    if cuda.is_dir():
        benchmark = "random_label_mnist"
        runs = collect(cuda, benchmark, None)
        body.extend(["", *summarize(benchmark, cuda.name, runs, figures, " on CUDA")])
        if all(task_count(runs, method, seed) == TASKS for method in METHODS for seed in SEEDS):
            completed.add(benchmark)
    complete = completed == set(EXPERIMENTS)
    body.extend(["", "All full-protocol runs are complete." if complete else
                 "The tables include all task results saved so far.", ""])
    updated = before + START + "\n".join(body) + "\n" + END + after
    if report.read_text() == original:
        replace_if_changed(report, updated.encode())
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permuted-source", type=Path)
    args = parser.parse_args()
    refresh(Path(__file__).resolve().parents[1], args.permuted_source)


if __name__ == "__main__":
    main()
