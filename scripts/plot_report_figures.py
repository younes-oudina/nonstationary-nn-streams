"""Draw the figures of the report (report/latex) from the runs saved in results/phase1.

    python scripts/plot_report_figures.py

The figures are saved as PDF in results/figures/report/, where main.tex reads them.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results" / "phase1"
OUT = REPO / "results" / "figures" / "report"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})


def accuracies(folder: str, prefix: str) -> np.ndarray:
    """Online accuracy A_t of each seed, as an array (seeds, tasks), in percent."""
    paths = sorted((RUNS / folder).glob(f"{prefix}-*.json"))
    return 100 * np.array([[t["online_accuracy"] for t in json.loads(p.read_text())["tasks"]]
                           for p in paths])


def plot_band(ax, acc: np.ndarray, color: str, label: str, marker: str | None = None) -> None:
    """Mean over the seeds, with a band of one standard deviation."""
    tasks = np.arange(1, acc.shape[1] + 1)
    mean, sd = acc.mean(axis=0), acc.std(axis=0, ddof=1)
    ax.fill_between(tasks, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
    ax.plot(tasks, mean, color=color, linewidth=1.5, label=label, marker=marker, markersize=3)


def intro_plasticity() -> None:
    """Fig. 1: loss of plasticity of online SGD on random-label MNIST (70 epochs, LeCun init).

    Left: the first 20 tasks, one point per task. Right: the 200 tasks.
    """
    runs = [
        (accuracies("random_label_mnist-lecun", "sgd"), "#257de0", "Online SGD"),
        (accuracies("random_label_mnist-lecun", "hard-reset"), "#f47230", "Hard Reset"),
        (accuracies("gamma/gamma1confirm", "k1-eta0.015"), "#6a4ce2",
         r"Soft Reset ($\eta_\gamma = 0.015$)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True,
                             gridspec_kw={"width_ratios": [1, 2]})
    for ax, tasks, title in zip(axes, (20, 200), ("(a) First 20 tasks", "(b) All 200 tasks")):
        for acc, color, label in runs:
            plot_band(ax, acc[:, :tasks], color, label, marker="o" if tasks == 20 else None)
        ax.axhline(10, color="#999999", linewidth=0.8, linestyle=":")
        ax.text(tasks, 11, "chance", ha="right", va="bottom", color="#666666", fontsize=8)
        ax.set(xlim=(1, tasks), ylim=(0, 85), xlabel="Task")
        ax.set_title(title, loc="left")
        ax.grid(color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("Online accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "intro-plasticity.pdf")
    plt.close(fig)


CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")


def benchmark_examples() -> None:
    """Fig. of Section 4: one image of each benchmark in the first three tasks of its stream.

    The streams are those of the runs (configs, seed 0). Permuted MNIST changes the pixels and
    keeps the label; the random-label benchmarks keep the image and draw a new label.
    """
    from softresets.data.build import build_stream

    tasks = (0, 1, 2)
    permuted = build_stream(REPO / "configs/permuted_mnist.yaml", seed=0, download=False)
    mnist = build_stream(REPO / "configs/random_label_mnist.yaml", seed=0, download=False)
    cifar = build_stream(REPO / "configs/random_label_cifar10.yaml", seed=0, download=False)
    i_mnist, i_cifar = 0, 3  # a "7" and an airplane, whose random labels differ from the true one

    def gray(x):
        return x.reshape(-1, x.shape[-1]) if x.ndim == 3 else x.reshape(28, 28)

    rows = [
        ("Permuted\nMNIST",
         [(gray(permuted.x[i_mnist]), f"class {int(permuted.y[i_mnist])}")]
         + [(gray(permuted.x[i_mnist, permuted.permutation(k)]), f"label {int(permuted.y[i_mnist])}")
            for k in tasks]),
        ("Random-label\nMNIST",
         [(mnist.x[i_mnist, 0], f"class {int(mnist.y[i_mnist])}")]
         + [(mnist.x[i_mnist, 0], f"label {int(mnist.labels(k)[i_mnist])}") for k in tasks]),
        ("Random-label\nCIFAR-10",
         [(cifar.x[i_cifar].permute(1, 2, 0), CIFAR10_CLASSES[int(cifar.y[i_cifar])])]
         + [(cifar.x[i_cifar].permute(1, 2, 0), CIFAR10_CLASSES[int(cifar.labels(k)[i_cifar])])
            for k in tasks]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(5.0, 4.1),
                             gridspec_kw={"wspace": 0.15, "hspace": 0.45})
    for r, (name, cells) in enumerate(rows):
        for c, (image, label) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(image.numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(label, fontsize=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
    for c, title in enumerate(["Original image", "Task 1", "Task 2", "Task 3"]):
        axes[0, c].set_title(title)
    # Time arrow above the three tasks.
    axes[0, 1].annotate("", xy=(1.0, 1.32), xycoords=axes[0, 3].transAxes,
                        xytext=(0.0, 1.32), textcoords=axes[0, 1].transAxes,
                        arrowprops={"arrowstyle": "-|>", "mutation_scale": 10,
                                    "color": "#444444", "linewidth": 0.8},
                        annotation_clip=False)
    axes[0, 2].text(0.5, 1.38, "time: the tasks follow each other", ha="center", va="bottom",
                    fontsize=8, color="#444444", transform=axes[0, 2].transAxes)
    fig.savefig(OUT / "benchmark-examples.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    intro_plasticity()
    benchmark_examples()
    print(f"saved in {OUT}")
