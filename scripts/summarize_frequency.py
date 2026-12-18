"""Write per-block, per-tensor diagnostics to stdout as CSV, including partial runs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def summarize(folder):
    meta = json.loads((folder / "meta.json").read_text())
    cumulative = np.zeros(len(meta["names"]))
    for index, file in enumerate(sorted(folder.glob("[0-9][0-9].npz"))):
        if int(file.stem) != index:
            raise ValueError(f"Missing earlier block before {file}")
        with np.load(file) as data:
            if "gamma" not in data:
                continue
            gamma = data["gamma"].astype(float)
            with np.errstate(divide="ignore"):
                block = -np.log(gamma).sum(0)
            cumulative += block
            n = data.get("retention_size", data["size"])
            g = data["grad"]
            if g.ndim == 3:
                g = g.mean(1)
            if meta.get("policy") != "frozen":
                np.testing.assert_allclose(gamma, np.clip(1 - meta["eta"] * g, 0, 1), atol=1e-6)
            for k, name in enumerate(meta["names"]):
                yield dict(run=folder.name, block=index+1, tensor=name,
                           accuracy=float(data["accuracy"].mean()), estimates=int((n > 0).sum()),
                           mean_reset=(1-gamma[:, k]).mean(), block_neg_log=block[k],
                           cumulative_neg_log=cumulative[k], product=np.exp(-cumulative[k]),
                           zeros=int((gamma[:, k] == 0).sum()),
                           batch_var=data["batch_var"][k] if "probe" in data else "",
                           prior_var=data["prior_var"][k] if "probe" in data else "")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results/diagnostics"
    writer = None
    for folder in sorted((root / (sys.argv[1] if len(sys.argv)>1 else "frequency")).glob("*")):
        if not (folder / "meta.json").exists():
            continue
        for row in summarize(folder):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
