"""Rebuild the random-label MNIST comparison and tables from tracked JSON."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/phase1"
FIG = ROOT / "results/figures/phase1"
BASE = DATA / "random_label_mnist-lecun"


def read(path, seed, n, method, k=None, eta=None):
    run = json.loads(path.read_text())
    assert run["seed"] == seed and run["method"] == method and run["status"] == "complete", path
    assert run["steps_per_task"] == 5530
    assert [t["task"] for t in run["tasks"]] == list(range(n))
    if k:
        opt = run["soft_reset"]
        assert (opt.get("gamma_steps", 1), opt["retention_lr"]) == (k, eta)
        assert opt["prior_std"] == .00625 and opt["s"] == .6
    scores = np.array([t["online_accuracy"] for t in run["tasks"]]) * 100
    assert np.all((0 <= scores) & (scores <= 100))
    assert np.isclose(scores.mean(), 100 * run["mean_online_accuracy"])
    return scores


def gamma(folder, k, eta, n):
    return np.stack([read(DATA / "gamma" / folder / f"k{k}-eta{eta}-seed{i}.json",
                          i, n, "soft-reset", k, eta) for i in range(3)])


def table(entries, hard):
    n = hard.shape[1]
    mid = n // 2
    lines = [f"| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | 1–{mid} | {mid+1}–{n} | Δ vs Hard |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, a in entries.items():
        scores = a.mean(1)
        cells = [name, *(f"{v:.2f}" for v in scores),
                 f"{scores.mean():.2f} ± {scores.std(ddof=1):.2f}",
                 f"{a[:, :mid].mean():.2f}", f"{a[:, mid:].mean():.2f}", f"{(a-hard).mean():+.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    curves = {}
    for method, label in [("sgd", "Online SGD"), ("hard-reset", "Hard Reset"),
                          ("l2-init", "L2 Init"), ("soft-reset", "Soft Reset · K=1")]:
        curves[label] = np.stack([read(BASE / f"{method}-{i}.json", i, 200, method) for i in range(3)])
    hard = curves["Hard Reset"]
    for eta in (.003, .005):
        curves[f"K=5 · ηγ={eta}"] = gamma("confirmation", 5, eta, 200)
    screen = {"Hard Reset": hard[:, :20]}
    for k in (5, 10):
        for eta in (.001, .002, .003, .005, .007, .01, .1):
            folder = "coarse" if eta in (.001, .01, .1) else "fine"
            screen[f"K={k} · ηγ={eta}"] = gamma(folder, k, eta, 20)
    colors = ["#bc4344", "#e17816", "#996122", "#458fc4", "#007957", "#7243a8"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), width_ratios=[1.55, 1])
    for ax, title in zip(axes, ["Random-label MNIST · 200 tasks", "Paired margin over Hard Reset"]):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.22)
        ax.set(xlim=(1, 200), xticks=[1, 50, 100, 150, 200], xlabel="Task")
    axes[0].set(ylabel="Mean online accuracy (%)", ylim=(0, 100))
    axes[1].set_ylabel("Difference (percentage points)")
    axes[1].axhline(0, color="#26344a", lw=1.1)
    x = np.arange(1, 201)
    for i, ((name, a), color) in enumerate(zip(curves.items(), colors)):
        for ax, values in [(axes[0], a), (axes[1], a-hard)]:
            if ax is axes[1] and i < 4:
                continue
            avg, sd = values.mean(0), values.std(0, ddof=1)
            ax.fill_between(x, avg-sd, avg+sd, color=color, alpha=.13, lw=0)
            ax.plot(x, avg, color=color, lw=1.4, label=name)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"gamma-comparison.{ext}", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for k, ax in zip((5, 10), axes):
        for label, scores in screen.items():
            if label == "Hard Reset" or label.startswith(f"K={k} "):
                ax.plot(range(1, 21), scores.mean(0), label=label.split("=")[-1],
                        color="#222222" if label == "Hard Reset" else None,
                        ls="--" if label == "Hard Reset" else "-", lw=1.6)
        ax.set(title=f"K = {k} retention updates", xlabel="Task", xlim=(1, 20),
               xticks=[1, 5, 10, 15, 20], ylim=(0, 85))
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean online accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=8,
               title="Retention learning rate", frameon=False)
    fig.tight_layout(rect=(0, .14, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"gamma-sweep.{ext}", dpi=190)
    report = ROOT / "report/mnist70-slurm.md"
    text = report.read_text()
    for key, block in [("confirmation", table(curves, hard)), ("sweep", table(screen, hard[:, :20]))]:
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        left, rest = text.split(start)
        _, right = rest.split(end)
        text = left + start + "\n" + block + "\n" + end + right
    report.write_text(text)


if __name__ == "__main__":
    main()
