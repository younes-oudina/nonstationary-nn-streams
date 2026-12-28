"""Rebuild paired MNIST comparisons from the archived Slurm outputs."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/phase1/oneback"
FIG = ROOT / "results/figures/phase1"
LONG = DATA / "oneback200/1193436"
SEEDS = (1, 2, 3)


def read(path, n):
    d = json.loads(path.read_text())
    assert d["status"] == "complete" and d["steps_per_task"] == 5530, path
    assert [t["task"] for t in d["tasks"]] == list(range(n)), path
    a = np.array([t["online_accuracy"] for t in d["tasks"]])
    assert np.isclose(a.mean(), d["mean_online_accuracy"]) and ((0 <= a) & (a <= 1)).all()
    seconds = np.array([t["seconds"] for t in d["tasks"]])
    if d["method"] == "one-backward":
        seconds = seconds.cumsum()
        assert np.isclose(seconds[-1], d["training_seconds"])
    assert (np.diff(seconds) > 0).all()
    return d, a * 100, seconds / 60


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    with (DATA / "slurm.psv").open() as f:
        wall = {r["JobID"]: int(r["ElapsedRaw"]) for r in csv.DictReader(f, delimiter="|")
                if r["State"] == "COMPLETED" and r["Partition"] == "P100"}
    rows = []
    short = sorted((DATA / "oneback20").glob("*/*.json"))
    assert len(short) == 23
    for p in short:
        d, a, t = read(p, 20)
        rows.append([p.parent.name, d["method"], d["seed"], d.get("eta", .015),
                     *[round(v, 4) for v in (a.mean(), a[10:].mean(), t[-1])]])
    with (DATA / "screening.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array", "method", "seed", "eta", "accuracy_pct", "last10_pct", "minutes"])
        w.writerows(rows)

    groups = []
    for original in (True, False):
        group = []
        for i in SEEDS:
            if original:
                p = (DATA.parent / f"gamma/gamma1confirm/k1-eta0.015-seed{i}.json"
                     if i < 3 else LONG / "original-eta0.015-seed3.json")
                job = f"1186691_{i}" if i < 3 else "1193436_0"
            else:
                p = LONG / f"eta0.014-seed{i}.json"
                job = f"1193436_{i}"
            d, a, t = read(p, 200)
            if original and i == 1:
                cfg = d["config"]
            assert d["seed"] == i and d["config"] == cfg
            if original:
                assert d["soft_reset"]["retention_lr"] == .015
                assert d["soft_reset"].get("gamma_steps", 1) == 1
            else:
                assert d["eta"] == .014
            group.append((a, t, wall[job]))
        groups.append(tuple(map(np.array, zip(*group))))
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    x = np.arange(1, 201)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), width_ratios=[2, 1.25, 1], layout="constrained")
    for ax, title, y in zip(axes, ["A   Online accuracy", "B   Cumulative training time",
                                   "C   Slurm wall time"], ["Accuracy (%)", "Minutes", "Minutes per run"]):
        ax.set_title(title, loc="left", pad=12)
        ax.set_ylabel(y)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[:2]:
        ax.set(xlabel="Task", xlim=(1, 200), xticks=[1, 50, 100, 150, 200])
    axes[2].set(xticks=SEEDS, xlabel="Seed", ylim=(0, 170))
    for j, ((a, t, w), label, color) in enumerate(zip(groups, ["Original Soft Reset", "One-backward"],
                                                     ["#88499e", "#007968"])):
        print(label, a.mean(), a.mean(1).std(ddof=1), a[:, 20:].mean(), a[:, -50:].mean(),
              t[:, -1].mean(), w.mean())
        for ax, values in zip(axes, (a, t)):
            avg, sd = values.mean(0), values.std(0, ddof=1)
            ax.fill_between(x, avg-sd, avg+sd, color=color, alpha=.12, lw=0)
            ax.plot(x, avg, color=color, lw=1.35, label=label)
        bars = axes[2].bar(np.array(SEEDS)+(j-.5)*.36, w/60, .34, color=color)
        axes[2].bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="lower left", frameon=False, ncol=2)
    save(fig, "oneback-performance")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, key, title, ylabel, scale in zip(axes, ["mean_lambda", "reset_fraction"],
            ["A   Mean reset strength", "B   Frequency of positive resets"],
            ["Mean λ  (×10⁻⁴)", "Tensor updates (%)"], [1e4, 100]):
        for seed, color in zip(SEEDS, ["#214580", "#008477", "#b65121"]):
            d, _, _ = read(LONG / f"eta0.014-seed{seed}.json", 200)
            v = np.array([r[key] for r in d["tasks"]]).mean(1)*scale
            ax.plot(x, v, color=color, label=f"Seed {seed}", lw=1.2)
            print(seed, key, v.mean())
        ax.set_title(title, loc="left")
        ax.set(xlabel="Task", ylabel=ylabel, xlim=(1, 200), xticks=[1, 50, 100, 150, 200])
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=3, fontsize=9, frameon=False)
    save(fig, "oneback-retention")


def save(fig, name):
    for fmt in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{fmt}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
