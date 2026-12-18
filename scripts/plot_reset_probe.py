"""Plot the complete seed 3 batch probe and the independent seed 4 CPU replay."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from statistics import mean

import matplotlib.pyplot as plt

folder = Path("results/diagnostics/reset-probe")
fig, (ax, bar) = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={"width_ratios": [1.52, 1]})
fig.subplots_adjust(left=0.063, right=0.966, top=0.75, bottom=0.18, wspace=0.31)
ink, gray, green, orange, blue = "#122238", "#63728A", "#087965", "#bc481b", "#3e5b92"
fig.text(
    0.03,
    0.91,
    "Random-label MNIST  /  What happens after a short batch?",
    fontsize=17,
    weight="bold",
    color=ink,
)
fig.text(
    0.03,
    0.846,
    "LeCun initialization    •    70 epochs per task    •    10,000 images    •    Soft Reset with s = 0.6",
    color=gray,
    fontsize=11,
)
for a in [ax, bar]:
    a.spines[["left", "right", "top"]].set_visible(False)
    a.spines["bottom"].set_color("#AEB5C2")
    a.tick_params(axis="both", labelcolor=ink, length=0, pad=6)
    a.set_axisbelow(True)
ax.grid(axis="y", color="#e3e7ed")
for key, label, c, style in [
    ("original-soft", "Soft, all batches", orange, "-"),
    ("drop-soft", "Soft, full only", green, "-"),
    ("original-hard", "Hard, all batches", gray, "--"),
    ("drop-hard", "Hard, full only", blue, "--"),
]:
    rows = json.loads((folder / (key + "-seed3.json")).read_text())["tasks"]
    assert len(rows) == 20
    a = [100 * t["online_accuracy"] for t in rows]
    ax.plot(
        range(1, 21),
        a,
        c=c,
        linestyle=style,
        linewidth=2 if style == "-" else 1.3,
        marker="o" if style == "-" else None,
        ms=3,
        label=label,
    )
ax.set_title(
    "A   Online accuracy by task (%)", loc="left", pad=10, fontsize=12, color=ink, weight="bold"
)
ax.set_xlim(0.7, 20.3)
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_ylim(25, 70)
ax.set_yticks([30, 40, 50, 60, 70])
ax.legend(ncol=2, frameon=False, loc="lower center", fontsize=8.5, columnspacing=1.5)
ax.set_xlabel("Task number  ·  GPU, seed 3", color=gray, fontsize=10, labelpad=9)
data = json.loads((folder / "replay-cpu-seed4.json").read_text())["transitions"]
assert len(data) == 207
scores = [
    100 * mean(d["branches"][k]["accuracy"] for d in data)
    for k in ["ordinary", "sgd", "skip", "scaled"]
]
bar.set_title(
    "B   Accuracy on the next batch (%)", loc="left", pad=10, fontsize=12, color=ink, weight="bold"
)
bar.barh(range(4), scores, color=[orange, gray, blue, green], height=0.53)
bar.set_yticks(range(4), ["Original", "SGD only", "Skip", "1/8 step"])
bar.invert_yaxis()
bar.set_xlim(0, 63)
bar.grid(axis="x", color="#e3e7ed")
for i, v in enumerate(scores):
    bar.text(v + 1, i, f"{v:.1f}", va="center", color=ink, weight="bold", fontsize=10)
bar.set_xlabel("207 paired transitions  ·  CPU, seed 4", color=gray, fontsize=10, labelpad=9)
fig.text(
    0.03,
    0.023,
    "A excludes 16 reshuffled examples per epoch in the full-only runs.  B changes only the preceding 16-example update and holds the next batch fixed.",
    color=gray,
    fontsize=9,
)
dest = Path("results/figures/phase1/reset-probe.png")
dest.parent.mkdir(exist_ok=True, parents=True)
fig.savefig(dest, dpi=155, facecolor="white")
