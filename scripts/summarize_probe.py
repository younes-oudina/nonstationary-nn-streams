"""Print a matched Markdown summary of the reset diagnostics, including partial runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

DEFAULT = Path(__file__).resolve().parents[1] / "results/diagnostics/reset-probe"


def load_runs(folder, seed):
    runs = {}
    for path in sorted(folder.glob(f"*-seed{seed}.json")):
        if path.name.startswith("replay-"):
            continue
        data = json.loads(path.read_text())
        m, rows = data["meta"], data["tasks"]
        cfg = m["config"]
        protocol, policy = m["protocol"], m["policy"]
        key = (protocol, policy)
        size = cfg["stream"]["batch_size"]
        expected = cfg["stream"]["num_tasks"]
        full = protocol in ("drop", "iid")
        steps, examples = (5460, 698880) if full else (5530, 700000)
        if (
            key in runs
            or m["seed"] != seed
            or not 0 < len(rows) <= expected
            or (data["status"] == "complete") != (len(rows) == expected)
            or size != 128
            or cfg["stream"]["epochs_per_task"] != 70
            or cfg["data"]["num_images"] != 10000
            or cfg["data"]["split"] != ("train" if protocol == "train" else "test")
            or cfg["stream"]["label_mode"] != ("permute" if protocol == "permute" else "uniform")
            or cfg["stream"]["crop_mode"] != ("redraw" if protocol == "redraw" else "fixed")
            or cfg["model"]["init"] != ("pytorch_default" if protocol == "pytorch" else "lecun")
            or cfg["optim"]["lr"] != 0.1
        ):
            raise ValueError(f"Unexpected protocol or duplicate in {path}")
        if policy not in ("hard", "sgd") and (
            (m["s"], m["eta"], m["prior_std"]) != (0.6, 0.1, 0.00625)
            or m["names"][0] != "hidden.0.weight"
        ):
            raise ValueError(f"Unexpected Soft Reset settings in {path}")
        for i, t in enumerate(rows):
            if (
                t["task"] != i
                or t["steps"] != steps
                or t["examples"] != examples
                or not 0 <= t["online_accuracy"] <= 1
                or not 0 <= t["example_accuracy"] <= 1
                or len(t["epoch_accuracy"]) != 70
                or abs(mean(t["epoch_accuracy"]) - t["online_accuracy"]) > 1e-7
            ):
                raise ValueError(f"Invalid record in {path}, task {i}")
        runs[key] = rows
    return runs


def score(rows, metric="online_accuracy"):
    return 100 * mean(t[metric] for t in rows)


def compare(runs, keys, limit=None):
    """Use only the common task prefix. Never compare a completed run to a partial mean."""
    if not all(key in runs for key in keys):
        return None
    n = min(len(runs[key]) for key in keys)
    if limit is not None:
        n = min(limit, n)
    return n, [score(runs[key][:n]) for key in keys]


def report(runs):
    print("### Paired results")
    print()
    print(
        "Each row uses the same seed and task prefix for both methods. "
        "The last column measures the change in the Soft minus Hard gap relative "
        "to the original protocol on that same prefix. Values are percentages or points."
    )
    print()
    print("| Protocol | Tasks | Soft | Hard | Gap | Change in gap |")
    print("|---|---:|---:|---:|---:|---:|")
    base = [("original", "soft"), ("original", "hard")]
    for name in ("original", "drop", "scaled", "permute", "train", "redraw", "iid", "pytorch"):
        pair = compare(runs, [(name, "soft"), (name, "hard"), *base])
        if pair:
            n, (s, h, bs, bh) = pair
            print(f"| {name} | {n} | {s:.2f} | {h:.2f} | {s - h:+.2f} | {s - h - bs + bh:+.2f} |")
    print()
    print("### Controls on the original data")
    print()
    print("| Policy | Tasks | Accuracy | Original Soft | Difference |")
    print("|---|---:|---:|---:|---:|")
    for policy in ("tail-sgd", "constant-lr", "window", "oracle", "sgd"):
        pair = compare(runs, [("original", policy), base[0]])
        if pair:
            n, (trial, ref) = pair
            print(f"| {policy} | {n} | {trial:.2f} | {ref:.2f} | {trial - ref:+.2f} |")
    print()
    print("### Individual runs")
    print()
    print(
        "These descriptive values use each file's available tasks. "
        "The last three columns count tasks by the location of their strongest "
        "first-layer weight reset. Ties use the first occurrence."
    )
    print()
    print(
        "| Protocol | Policy | Tasks | Batch mean | Example mean | First batch "
        "| Immediately after short batch | On short batch |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for (name, policy), rows in sorted(runs.items()):
        stats = "– | – | –"
        if "min_step" in rows[0]:
            ids = [t["min_step"][0] for t in rows if t["min_gamma"][0] < 1]
            first = ids.count(0)
            after = sum(i > 0 and i % 79 == 0 for i in ids)
            short = sum(i % 79 == 78 for i in ids)
            stats = (
                f"{first} | {after} | {short}" if rows[0]["steps"] == 5530 else f"{first} | – | –"
            )
        print(
            f"| {name} | {policy} | {len(rows)} | {score(rows):.2f} | "
            f"{score(rows, 'example_accuracy'):.2f} | {stats} |"
        )


def replay_report(data):
    rows = data["transitions"]
    n = data["completed_tasks"]
    if [(r["task"], r["epoch"]) for r in rows] != [(t, e) for t in range(n) for e in range(1, 70)]:
        raise ValueError("Unexpected replay pairing")
    print()
    print(f"### Matched one-step replay on {data['device']} ({len(rows)} transitions)")
    print()
    print(
        "Each branch sees the same model before the short batch, the same following "
        "128 examples and the same prior noise. The next batch is scored before its update."
    )
    print()
    print(
        "| Short-batch action | Next accuracy | Next cross-entropy | First-layer reset "
        "| Output reset | First-layer resets >10% |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for arm in ("ordinary", "sgd", "scaled", "skip"):
        vals = [r["branches"][arm] for r in rows]
        first = [v["reset"][0] for v in vals]
        head = [v["reset"][8] for v in vals]
        print(
            f"| {arm} | {score(vals, 'accuracy'):.2f}% | {mean(v['loss'] for v in vals):.3f} "
            f"| {100 * mean(first):.2f}% | {100 * mean(head):.2f}% | {sum(x > 0.1 for x in first)} |"
        )


def confirmation(folder):
    """Reuse the first 20 tasks of the three archived controls, never their 200-task means."""
    ref = folder.parents[1] / "phase1/random_label_mnist-lecun"
    pairs = []
    for seed in range(3):
        values = []
        for method in ("soft-reset", "hard-reset"):
            name = f"{method}-{seed}.json"
            trial = folder / name
            if not trial.exists():
                break
            full = json.loads(trial.read_text())
            if full["status"] != "complete":
                break
            base = json.loads((ref / name).read_text())
            config = base["config"]
            config["stream"].update(drop_last=True, num_tasks=20)
            if (
                full["config"] != config
                or full["seed"] != seed
                or base["seed"] != seed
                or base["status"] != "complete"
                or full["method"] != method
                or base["method"] != method
                or full["steps_per_task"] != 5460
                or base["steps_per_task"] != 5530
                or len(full["tasks"]) != 20
                or base.get("soft_reset") != full.get("soft_reset")
            ):
                raise ValueError(f"Unmatched run {name}")
            for data in (base, full):
                rows = data["tasks"][:20]
                if len(rows) != 20 or any(
                    t["task"] != i or not 0 <= t["online_accuracy"] <= 1 for i, t in enumerate(rows)
                ):
                    raise ValueError(f"Invalid record in {name}")
                values.append(score(rows))
        if len(values) == 4:
            pairs.append((seed, *values))
    if not pairs:
        print("No completed seed pairs yet.")
        return
    print("| Seed | Original Soft | Full Soft | Original Hard | Full Hard | Change in gap |")
    print("|---|---:|---:|---:|---:|---:|")
    if len(pairs) == 3:
        pairs.append(("Mean", *(mean(col) for col in list(zip(*pairs, strict=True))[1:])))
    for seed, so, sf, ho, hf in pairs:
        print(f"| {seed} | {so:.2f} | {sf:.2f} | {ho:.2f} | {hf:.2f} | {sf - hf - so + ho:+.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--confirm", action="store_true", help="compare drop-last seeds 0–2")
    args = parser.parse_args()
    if args.confirm:
        confirmation(args.folder.parent / "confirm-drop")
        return
    runs = load_runs(args.folder, args.seed)
    replays = sorted(args.folder.glob(f"replay-*-seed{args.seed}.json"))
    if not runs and not replays:
        parser.error("No probe results for this seed")
    print(f"## Diagnostic snapshot · seed {args.seed}\n")
    if runs:
        report(runs)
    for f in replays:
        replay_report(json.loads(f.read_text()))


if __name__ == "__main__":
    main()
