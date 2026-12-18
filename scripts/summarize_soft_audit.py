"""Validate the uncropped audit against matched crop20 labels and Hard Reset."""
from pathlib import Path
import csv
import json
import sys
import statistics

root = Path(__file__).resolve().parents[1] / "results/diagnostics"
writer = None
groups = {}
for path in sorted((root / "soft-audit").glob("*/run.json")):
    d = json.loads(path.read_text())
    c, seed, rows = d["case"], d["seed"], d["tasks"]
    n = d["config"]["stream"]["num_tasks"]
    if d["status"] == "complete":
        assert len(rows) == n
    ref = json.loads((root / "crop20" / f"uncropped-hard-reset-{seed}.json").read_text())
    for i, t in enumerate(rows):
        assert t["task"] == i and t["label_sha256"] == ref["tasks"][i]["label_sha256"]
    delta = [t["online_accuracy"] - ref["tasks"][i]["online_accuracy"] for i,t in enumerate(rows)]
    row = dict(**c, seed=seed, status=d["status"], tasks=len(rows), target=n,
               mean=d.get("mean"), paired_delta=statistics.mean(delta) if delta else None,
               first3=statistics.mean(t["online_accuracy"] for t in rows[:3]) if len(rows)>=3 else None)
    if writer is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=row)
        writer.writeheader()
    writer.writerow(row)
    if d["status"] == "complete" and n == 20:
        groups.setdefault(c["tag"], {})[seed] = row
for tag, seeds in groups.items():
    if len(seeds) == 3:
        scores = [r["mean"] for r in seeds.values()]
        diff = [r["paired_delta"] for r in seeds.values()]
        print(tag, "mean", statistics.mean(scores), "SD", statistics.stdev(scores),
              "paired differences", diff, file=sys.stderr)
