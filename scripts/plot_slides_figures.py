"""Draw the figures of the slides (report/slides) from the runs saved in results/phase1.

    python scripts/plot_slides_figures.py

The figures are saved as PDF in results/figures/slides/, where main.tex reads them. They reuse
the helpers of plot_report_figures.py, with larger fonts for a projector.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from plot_report_figures import REPO, accuracies, plot_band

OUT = REPO / "results" / "figures" / "slides"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9})


def plasticity_sgd() -> None:
    """Loss of plasticity: online SGD on random-label MNIST, first 20 tasks, one point per task."""
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    plot_band(ax, accuracies("random_label_mnist-lecun", "sgd")[:, :20], "#257de0",
              "Online SGD", marker="o")
    ax.axhline(10, color="#999999", linewidth=0.8, linestyle=":")
    ax.text(20, 11, "chance", ha="right", va="bottom", color="#666666", fontsize=9)
    ax.set(xlim=(1, 20), ylim=(0, 85), xticks=[1, 5, 10, 15, 20],
           xlabel="Task $k$", ylabel="Online accuracy $A_k$ (%)")
    ax.set_title("Online SGD, random-label MNIST", loc="left")
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "plasticity-sgd.pdf", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plasticity_sgd()
    print(f"saved in {OUT}")
