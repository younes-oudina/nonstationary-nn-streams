"""Matched random-label MNIST runs using the audited input transforms."""
import argparse
import hashlib
import itertools
import json
import os
from statistics import mean

import torch

from audit_hard import config, cases, prepare
from probe_resets import ROOT, build_stream, build_model, build_method, run_task

METHODS = ("hard-reset", "sgd", "l2-init", "soft-reset")
CROPS = ("fixed", "center", "uncropped")
GRID = list(itertools.product(range(3), METHODS, CROPS))
OPTIONS = dict(s=.6, retention_lr=.1, p=.1, prior_sampler="gaussian", l2_lambda=.001)


def settings(crop):
    case = dict(cases()[0], epochs=70, variant=crop)
    cfg = config(case)
    cfg["stream"]["num_tasks"] = 20
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(GRID)))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    seed, name, crop = GRID[args.index]
    torch.set_num_threads(1)
    cfg = settings(crop)
    stream = build_stream(cfg, seed, device=args.device, download=False)
    model = build_model(cfg, seed, args.device)
    method = build_method(name, cfg, model, seed, **OPTIONS)
    path = ROOT.parent / "crop20" / f"{crop}-{name}-{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(seed=seed, method=name, crop=crop, config=cfg, options=OPTIONS,
                  index=args.index, job=os.getenv("SLURM_JOB_ID"), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  tasks=[], status="running")
    print(path.name, flush=True)
    for task in stream:
        task = prepare(task, crop)
        side = 28 if crop == "uncropped" else 24
        if task.crop_size is not None or tuple(task.x.shape) != (10000, 1, side, side):
            raise ValueError("Unexpected image transform")
        row = run_task(task, method, "soft" if name == "soft-reset" else name, "original")
        if row["steps"] != 5530 or row["examples"] != 700000:
            raise ValueError("Unexpected training horizon")
        row["label_sha256"] = hashlib.sha256(task.y.cpu().numpy().tobytes()).hexdigest()
        record["tasks"].append(row)
        record["mean_online_accuracy"] = mean(t["online_accuracy"] for t in record["tasks"])
        if len(record["tasks"]) == 20:
            record["status"] = "complete"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(path)
        print(task.task_id, row["online_accuracy"], record["mean_online_accuracy"], flush=True)


if __name__ == "__main__":
    main()
