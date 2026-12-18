"""Check label pairing and summarize only complete three-seed comparisons."""
from pathlib import Path
import json
from statistics import mean, stdev

root = Path(__file__).resolve().parents[1] / "results/diagnostics/crop20"
labels, scores = {}, {}
for path in sorted(root.glob("*.json")):
    run = json.loads(path.read_text())
    seed, crop, name = run["seed"], run["crop"], run["method"]
    rows = run["tasks"]
    for i, row in enumerate(rows):
        assert row["task"] == i and row["steps"] == 5530
        assert labels.setdefault((seed, i), row["label_sha256"]) == row["label_sha256"]
    if run["status"] == "complete":
        assert len(rows) == 20
        scores[name, crop, seed] = mean(t["online_accuracy"] for t in rows)
print(f"{len(scores)}/36 complete")
for crop in ("fixed", "center", "uncropped"):
    for name in ("hard-reset", "sgd", "l2-init", "soft-reset"):
        values = [scores[name, crop, s] for s in range(3) if (name, crop, s) in scores]
        if len(values) == 3:
            print(f"{crop} {name}: {mean(values):.2%} ± {stdev(values):.2%}")
    if all((m, crop, s) in scores for m in ("soft-reset", "hard-reset") for s in range(3)):
        delta = [scores["soft-reset", crop, s] - scores["hard-reset", crop, s] for s in range(3)]
        print("Soft minus Hard in percentage points", [round(x*100, 2) for x in delta])
