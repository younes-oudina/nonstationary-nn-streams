"""Aggregate complete seed pairs without treating tasks as independent seeds."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "results/diagnostics/hard-audit"


def main():
    writer = None
    for case in range(30):
        files = sorted((folder / f"{case:02}").glob("s*-t*.json"))
        runs = [json.loads(p.read_text()) for p in files]
        if any("failure" in r for r in runs):
            print(f"{case:02} contains divergent training, excluded", file=sys.stderr)
            continue
        if len(runs) != 6:
            print(f"{case:02} incomplete ({len(runs)}/6)", file=sys.stderr)
            continue
        assert [(r["seed"], r["task"]) for r in runs] == [(s,t) for s in range(3) for t in range(2)]
        assert all(r["case"] == runs[0]["case"] for r in runs)
        for e in runs[0]["metrics"]:
            row = dict(index=case, **runs[0]["case"], horizon=int(e))
            for metric in runs[0]["metrics"][e]:
                means = [statistics.mean(r["metrics"][e][metric] for r in runs if r["seed"] == s)
                         for s in range(3)]
                row[metric] = statistics.mean(means)
                row[metric+"_sd"] = statistics.stdev(means)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
