"""Rebuild the single-step results after archiving the two Slurm arrays."""
import json

import matplotlib.pyplot as plt
import numpy as np

from plot_gamma import BASE, DATA, FIG, ROOT, read, table


def load(folder, k, rate, n):
    scores = []
    for seed in range(3):
        path = DATA / "gamma" / folder / f"k{k}-eta{rate:.3f}-seed{seed}.json"
        base = BASE / f"hard-reset-{seed}.json"
        cfg, ref = [json.loads(p.read_text())["config"] for p in (path, base)]
        for key in ("data", "model", "stream"):
            expected = dict(ref[key])
            if key == "stream":
                expected["num_tasks"] = n
            assert cfg[key] == expected, (path, key)
        scores.append(read(path, seed, n, "soft-reset", k, rate))
    return np.stack(scores)


def main():
    hard = np.stack([read(BASE / f"hard-reset-{i}.json", i, 200, "hard-reset")
                     for i in range(3)])
    rates = [.010, .012, .014, .015, .016, .018, .020, .022, .025, .030, .040, .050]
    sweep = {f"{r:.3f}": load("gamma1fine", 1, r, 20) for r in rates}
    curves = {"Hard Reset": hard}
    for k, r in [(1, .015), (1, .014), (5, .003), (5, .005)]:
        a = load("gamma1confirm" if k == 1 else "confirmation", k, r, 200)
        curves[f"K={k} · ηγ={r:.3f}"] = a
        print(k, r, "wins", (a > hard).sum(1), "last 50", a[:, -50:].mean(),
              "post-screen margin", (a-hard)[:, 20:].mean(1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    x = np.arange(1, 201)
    for ax, offset, title in zip(axes, (1, 3), ("One retention update", "Five retention updates")):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set(xlim=(1, 200), ylim=(20, 90), xticks=[1, 50, 100, 150, 200], xlabel="Task")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
        for i, c in zip([0, offset, offset+1], ["#b45212", "#006e75", "#7954b2"]):
            label, a = list(curves.items())[i]
            m, sd = a.mean(0), a.std(0, ddof=1)
            ax.fill_between(x, m-sd, m+sd, color=c, alpha=.12, lw=0)
            ax.plot(x, m, color=c, lw=1.25, label=label)
        for y in (46, 60):
            ax.axhline(y, color="#263344", ls="--", lw=1)
        ax.legend(loc="lower center", frameon=False, ncol=3, fontsize=9, columnspacing=1)
    axes[0].set_ylabel("Online accuracy (%)")
    fig.suptitle("Random-label MNIST   /   200 tasks   ·   mean ± 1 SD across three seeds", weight="bold")
    fig.text(.5, .025, "Dashed lines approximate Figure 2 (center) by eye: Hard Reset ≈ 46% and Soft Reset ≈ 60%.",
             ha="center")
    fig.tight_layout(rect=(0, .065, 1, .98))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"gamma1-comparison.{ext}", dpi=190)
    report = ROOT / "report/mnist70-slurm.md"
    text = report.read_text()
    for key, block in [("long1", table(curves, hard)), ("short1", table(sweep, hard[:, :20]))]:
        left, rest = text.split(f"<!-- {key} -->")
        _, right = rest.split(f"<!-- /{key} -->")
        text = f"{left}<!-- {key} -->\n{block}\n<!-- /{key} -->{right}"
    report.write_text(text)


if __name__ == "__main__":
    main()
