"""Replay each short-to-full transition four ways from exactly the same state.

This local one-step test never uses the next label to train a branch. Only the
ordinary 16-example update is carried forward. The alternate paths are discarded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from probe_resets import ROOT, make_config

from softresets.data import build_stream
from softresets.models import build_model
from softresets.optim import build_method


def replay(method, tail, following, batch_size):
    """Measure next-batch predictions and proposed resets at matched noise."""
    x, y = tail
    x_next, y_next = following
    if not (len(y) < batch_size == len(y_next)):
        raise ValueError("Expected a short batch followed by a full batch")
    params = list(method.params.values())
    start = [p.detach().clone() for p in params]
    gamma = method.estimate_retention(x, y)
    rng = method.generator.get_state()
    base_lr = method.lr
    records = {}

    def restore():
        with torch.no_grad():
            for p, original in zip(params, start, strict=True):
                p.copy_(original)
        method.generator.set_state(rng)
        method.lr = base_lr

    try:
        for branch in ("skip", "sgd", "scaled", "ordinary"):
            restore()
            if branch == "scaled":
                method.lr *= len(y) / batch_size
            if branch != "skip":
                method.update(x, y, torch.ones_like(gamma) if branch == "sgd" else gamma)
            method.lr = base_lr
            with torch.no_grad():
                logits = method.model(x_next)
                loss = torch.nn.functional.cross_entropy(logits, y_next)
                acc = (logits.argmax(1) == y_next).float().mean()
            proposed = method.estimate_retention(x_next, y_next)
            records[branch] = {
                "loss": loss.item(),
                "accuracy": acc.item(),
                "reset": (1 - proposed).tolist(),
            }
    finally:
        restore()
    # Commit only the actual tail update and consume its single noise draw.
    method.update(x, y, gamma)
    method.retention = gamma
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = make_config("original", args.tasks)
    stream = build_stream(cfg, args.seed, device=args.device, download=False)
    model = build_model(cfg, args.seed, args.device)
    method = build_method("soft-reset", cfg, model, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"replay-{args.device}-seed{args.seed}.json"
    if path.exists():
        raise SystemExit(f"Use a fresh output directory, {path} exists")
    data = {
        "config": cfg,
        "seed": args.seed,
        "device": args.device,
        "torch": str(torch.__version__),
        "names": list(method.params),
        "transitions": [],
    }
    for task in stream:
        method.start_task()
        pending = None
        epoch = 0
        for x, y in task.batches():
            if pending is not None:
                rows = replay(method, pending, (x, y), task.batch_size)
                data["transitions"].append({"task": task.task_id, "epoch": epoch, "branches": rows})
                pending = None
            if len(y) < task.batch_size:
                epoch += 1
                pending = (x, y)
            else:
                method.step(x, y)
        if pending is not None:
            method.step(*pending)
        # Exclude true label switches, for which a strong reset is desirable.
        data["completed_tasks"] = task.task_id + 1
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
        tmp.replace(path)
        print(
            "Completed", task.task_id + 1, "tasks,", len(data["transitions"]), "pairs", flush=True
        )


if __name__ == "__main__":
    main()
