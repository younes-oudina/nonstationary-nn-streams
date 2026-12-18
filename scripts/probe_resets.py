"""Paired tests of batch construction and reset timing on random-label MNIST.

Run from the repository root with PYTHONPATH=src. All modifications are confined
to this diagnostic, including the two controls that reveal task boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from softresets.config import REPO_ROOT, load_config
from softresets.data import build_stream
from softresets.metrics import batch_accuracy
from softresets.models import build_model
from softresets.optim import SoftReset, build_method

PROTOCOLS = ("original", "drop", "scaled", "permute", "train", "redraw", "iid", "pytorch")
POLICIES = ("soft", "hard", "tail-sgd", "window", "oracle", "constant-lr", "sgd")
ROOT = REPO_ROOT / "results" / "diagnostics" / "reset-probe"


def make_config(protocol, tasks):
    cfg = load_config(REPO_ROOT / "configs/random_label_mnist.yaml")
    cfg["stream"]["num_tasks"] = tasks
    cfg["model"]["init"] = "pytorch_default" if protocol == "pytorch" else "lecun"
    if protocol == "permute":
        cfg["stream"]["label_mode"] = "permute"
    if protocol == "train":
        cfg["data"]["split"] = "train"
    if protocol == "redraw":
        cfg["stream"]["crop_mode"] = "redraw"
    return cfg


def batches(task, protocol):
    if protocol == "iid":
        # Matched number of full batches to 'drop', with replacement.
        g = torch.Generator().manual_seed(1000003 * task.seed + task.task_id)
        n = len(task.y)
        for _ in range(task.epochs):
            ids = torch.randint(n, (n // task.batch_size, task.batch_size), generator=g)
            for idx in ids.to(task.y.device):
                yield task.x[idx].flatten(1), task.y[idx]
    else:
        for x, y in task.batches():
            if protocol != "drop" or len(y) == task.batch_size:
                yield x, y


def soft_step(method, x, y, policy, step, short, task_id):
    # All learned policies draw exactly the same noise on the same batch schedule.
    # An intervention changes the applied gamma, never the predicted logits.
    if policy == "soft":
        logits = method.step(x, y)
        return logits, method.retention, method.retention
    with torch.no_grad():
        logits = method.model(x)
    if policy == "oracle":
        gamma = torch.full_like(method.retention, 0.4 if step == 0 and task_id > 0 else 1.0)
        proposed = None
    else:
        proposed = method.estimate_retention(x, y)
        suppress = (policy == "tail-sgd" and short) or (policy == "window" and step >= 32)
        gamma = torch.ones_like(proposed) if suppress else proposed
    if policy == "constant-lr":
        method.reset(gamma)
        grads = method.gradients(x, y)
        with torch.no_grad():
            for p, grad in zip(method.params.values(), grads, strict=True):
                p.sub_(method.lr * grad)
    else:
        method.update(x, y, gamma)
    method.retention = gamma
    return logits, gamma, proposed


def summarize(accuracy, sizes, batch_size, epochs, applied, proposed):
    a = torch.stack(accuracy).cpu().double()
    b = torch.tensor(sizes)
    if not torch.isfinite(a).all() or len(a) % epochs:
        raise ValueError("Invalid accuracy or incomplete epoch")
    row = {
        "steps": len(a),
        "examples": int(b.sum()),
        "online_accuracy": a.mean().item(),
        "example_accuracy": ((a * b).sum() / b.sum()).item(),
        "epoch_accuracy": a.reshape(epochs, -1).mean(1).tolist(),
    }
    if not applied:
        return row
    g = torch.stack(applied).cpu().double()
    if not ((g >= 0) & (g <= 1)).all():
        raise ValueError("Invalid retention")
    short = b < batch_size
    step = torch.arange(len(b))
    groups = {
        "first": step == 0,
        "next31": (step > 0) & (step < 32),
        "interior_full": (step >= 32) & ~short,
        "short": short,
        "pre_short": torch.roll(short, -1),
    }
    row["min_gamma"] = g.amin(0).tolist()
    row["min_step"] = g.argmin(0).tolist()
    row["groups"] = {}
    raw = torch.stack(proposed).cpu().double() if proposed else None
    for name, mask in groups.items():
        if not mask.any():
            continue
        selected = g[mask]
        group = {
            "n": int(mask.sum()),
            "mean_reset": (1 - selected).mean(0).tolist(),
            "count_below_09": (selected < 0.9).sum(0).tolist(),
            "accuracy": a[mask].mean().item(),
        }
        if raw is not None:
            group["proposed_reset"] = (1 - raw[mask]).mean(0).tolist()
        row["groups"][name] = group
    return row


def scaled_step(method, x, y, batch_size):
    """Match the full batch's coefficient per example. Do not change gamma estimation."""
    factor = len(y) / batch_size
    if isinstance(method, SoftReset):
        base = method.lr
        try:
            method.lr *= factor
            return method.step(x, y)
        finally:
            method.lr = base
    group = method.optimizer.param_groups[0]
    base = group["lr"]
    try:
        group["lr"] *= factor
        return method.step(x, y)
    finally:
        group["lr"] = base


def run_task(task, method, policy, protocol):
    method.start_task()
    accuracy, sizes, applied, proposed = [], [], [], []
    for i, (x, y) in enumerate(batches(task, protocol)):
        if protocol == "scaled" and len(y) < task.batch_size:
            pred = scaled_step(method, x, y, task.batch_size)
            if isinstance(method, SoftReset):
                applied.append(method.retention)
                proposed.append(method.retention)
        elif isinstance(method, SoftReset):
            pred, gamma, raw = soft_step(
                method, x, y, policy, i, len(y) < task.batch_size, task.task_id
            )
            applied.append(gamma)
            if raw is not None:
                proposed.append(raw)
        else:
            pred = method.step(x, y)
        accuracy.append(batch_accuracy(pred, y))
        sizes.append(len(y))
    if not all(p.isfinite().all() for p in method.model.parameters()):
        raise FloatingPointError("Nonfinite parameters")
    return {
        "task": task.task_id,
        **summarize(accuracy, sizes, task.batch_size, task.epochs, applied, proposed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.tasks < 1 or (args.policy == "tail-sgd" and args.protocol in ("drop", "iid")):
        parser.error("Choose a positive task count and a protocol with tails for tail-sgd")
    if args.protocol == "scaled" and args.policy not in ("soft", "hard"):
        parser.error("Use scaled with soft or hard")
    torch.set_num_threads(1)
    cfg = make_config(args.protocol, args.tasks)
    stream = build_stream(cfg, args.seed, device=args.device, download=False)
    model = build_model(cfg, args.seed, args.device)
    name = {"hard": "hard-reset", "sgd": "sgd"}.get(args.policy, "soft-reset")
    method = build_method(name, cfg, model, args.seed, s=0.6, retention_lr=0.1, p=0.1)
    soft = isinstance(method, SoftReset)
    meta = {
        "config": cfg,
        "protocol": args.protocol,
        "policy": args.policy,
        "seed": args.seed,
        "device": args.device,
        "torch": str(torch.__version__),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if soft:
        meta.update(
            s=method.s,
            eta=method.retention_lr,
            prior_std=method.prior_std,
            names=list(method.params),
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.protocol}-{args.policy}-seed{args.seed}"
    output = args.output_dir / (stem + ".json")
    ckpt = output.with_suffix(".ckpt")
    rows = []
    if output.exists():
        saved = json.loads(output.read_text())
        if saved["meta"] != meta:
            raise SystemExit("Output has different parameters")
        if saved["status"] == "complete":
            print("Already complete", output)
            return
        if not ckpt.exists():
            raise SystemExit("Missing checkpoint")
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise SystemExit("Checkpoint has different parameters")
        model.load_state_dict(state["model"])
        if soft:
            method.generator.set_state(state["rng"])
        rows = state["tasks"]
    for i in range(len(rows), len(stream)):
        row = run_task(stream.task(i), method, args.policy, args.protocol)
        rows.append(row)
        done = len(rows) == len(stream)
        if not done:
            state = {"meta": meta, "tasks": rows, "model": model.state_dict()}
            if soft:
                state["rng"] = method.generator.get_state()
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            tmp.replace(ckpt)
        result = {"meta": meta, "tasks": rows, "status": "complete" if done else "in_progress"}
        tmp = output.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(output)
        if done:
            ckpt.unlink(missing_ok=True)
        print(stem, i + 1, row["online_accuracy"], flush=True)


if __name__ == "__main__":
    main()
