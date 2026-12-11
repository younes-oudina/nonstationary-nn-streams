"""Run one seeded optimizer on one of the proposed Phase I MNIST benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from softresets.config import load_config
from softresets.data import build_stream
from softresets.metrics import OnlineAccuracy
from softresets.models import build_model
from softresets.optim import SoftReset

BENCHMARKS = ("permuted_mnist", "random_label_mnist")
METHODS = ("sgd", "hard-reset", "soft-reset")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=positive_int, help="override the config task count")
    parser.add_argument("--epochs", type=positive_int, help="override epochs per task")
    parser.add_argument("--label-mode", choices=("uniform", "permute"))
    parser.add_argument("--crop-mode", choices=("fixed", "redraw"))
    parser.add_argument("--split", choices=("train", "test"))
    parser.add_argument("--lr", type=float, help="override the base learning rate")
    parser.add_argument("--retention-lr", type=float, default=0.1)
    parser.add_argument("--s", type=float, default=0.6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--root", type=Path, help="directory containing downloaded MNIST")
    parser.add_argument("--download", action="store_true", help="download MNIST if absent")
    parser.add_argument("--output", type=Path, required=True, help="unique output JSON path")
    parser.add_argument("--checkpoint", type=Path, help="save and resume at task boundaries")
    parser.add_argument("--boundary-batches", type=int, default=32)
    args = parser.parse_args()
    if args.boundary_batches < 0:
        parser.error("--boundary-batches must be nonnegative")
    if args.benchmark != "random_label_mnist" and (args.crop_mode or args.label_mode):
        parser.error("--crop-mode and --label-mode require random_label_mnist")
    return args


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    cfg = load_config(f"configs/{args.benchmark}.yaml")
    for option, field in (
        ("tasks", "num_tasks"), ("epochs", "epochs_per_task"),
        ("label_mode", "label_mode"), ("crop_mode", "crop_mode"),
    ):
        value = getattr(args, option)
        if value is not None:
            cfg["stream"][field] = value
    if args.split is not None:
        cfg["data"]["split"] = args.split
    lr = args.lr if args.lr is not None else cfg["optim"]["lr"]
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError("the base learning rate must be finite and positive")
    cfg["optim"]["lr"] = lr

    torch.set_num_threads(args.threads)
    stream = build_stream(
        cfg, args.seed, root=args.root, device=args.device, download=args.download,
    )
    model = build_model(cfg, args.seed, args.device)
    params = tuple(model.parameters())
    initial = None
    if args.method == "hard-reset":
        initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    soft = None
    sgd = None
    prior_std = 0.1 / cfg["model"]["hidden_sizes"][0] ** 0.5
    if args.method == "soft-reset":
        soft = SoftReset(
            model, lr=lr, retention_lr=args.retention_lr, s=args.s,
            prior_std=prior_std, seed=args.seed,
        )
    else:
        sgd = torch.optim.SGD(params, lr=lr, foreach=True)

    payload = {
        "benchmark": args.benchmark, "method": args.method, "seed": args.seed,
        "config": cfg, "device": args.device, "threads": args.threads,
        "torch_version": str(torch.__version__), "platform": platform.platform(),
        "steps_per_task": stream.steps_per_task, "status": "in_progress", "tasks": [],
    }
    if soft is not None:
        payload["soft_reset"] = {
            "s": args.s, "retention_lr": args.retention_lr, "prior_std": prior_std,
            "parameter_names": list(soft.params), "boundary_batches": args.boundary_batches,
        }

    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.checkpoint is not None:
        args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        output_paths = (args.output.resolve(), args.output.with_suffix(".json.tmp").resolve())
        if args.checkpoint.resolve() in output_paths:
            raise ValueError("the checkpoint and JSON paths must differ")
        resume_and_train(args, stream, model, payload, params, initial, soft, sgd)
    else:
        with args.output.open("x") as file:
            json.dump(payload, file, indent=2)
        train(args, stream, model, payload, params, initial, soft, sgd)


def resume_and_train(args, stream, model, payload, params, initial, soft, sgd):
    import fcntl

    lock_path = args.checkpoint.with_name(args.checkpoint.name + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.checkpoint.exists():
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            saved = state["payload"]
            if any(saved.get(key) != value for key, value in payload.items()
                   if key not in {"status", "tasks"}):
                raise ValueError("checkpoint belongs to a different experiment or environment")
            payload = saved
            model.load_state_dict(state["model"])
            if soft is not None:
                soft.generator.set_state(state["retention_rng"])
            write_json(args.output, payload)
        elif args.output.exists():
            if json.loads(args.output.read_text()) != payload:
                raise FileExistsError(f"{args.output} has results but no checkpoint")
        else:
            write_json(args.output, payload)
        train(args, stream, model, payload, params, initial, soft, sgd)


def train(args, stream, model, payload, params, initial, soft, sgd):
    tasks = payload["tasks"]
    started = perf_counter() - (tasks[-1]["seconds"] if tasks else 0)
    for task_id in range(len(tasks), len(stream)):
        task = stream.task(task_id)
        metric = OnlineAccuracy()
        if initial is not None and task.task_id > 0:
            model.load_state_dict(initial)
        minimum = None
        boundary = []
        for batch, (x, y) in enumerate(task.batches()):
            if soft is None:
                sgd.zero_grad(set_to_none=True)
                logits = model(x)
                metric.update(logits, y)
                cross_entropy(logits, y).backward()
                sgd.step()
            else:
                with torch.no_grad():
                    metric.update(model(x), y)
                retention = soft.estimate_retention(x, y)
                soft.update(x, y, retention)
                minimum = retention if minimum is None else torch.minimum(minimum, retention)
                if batch < args.boundary_batches or batch >= len(task) - args.boundary_batches:
                    boundary.append((batch, retention))

        accuracy = metric.end_task()
        if not all(torch.isfinite(p).all().item() for p in params):
            raise FloatingPointError(f"nonfinite model parameters in task {task.task_id}")
        row = {
            "task": task.task_id, "online_accuracy": accuracy,
            "seconds": perf_counter() - started,
        }
        if minimum is not None:
            row["retention_min"] = minimum.tolist()
            if boundary:
                batch_ids, values = zip(*boundary, strict=True)
                row["retention_boundary"] = {
                    "batch": list(batch_ids), "values": torch.stack(values).tolist(),
                }
        payload["tasks"].append(row)
        payload["mean_online_accuracy"] = sum(row["online_accuracy"] for row in tasks) / len(tasks)
        payload["cumulative_error"] = payload.get("cumulative_error", 0) + metric.cumulative_error()
        if len(payload["tasks"]) == len(stream):
            payload["status"] = "complete"
        if args.checkpoint is not None:
            temporary = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
            torch.save({
                "model": model.state_dict(), "payload": payload,
                "retention_rng": soft.generator.get_state() if soft is not None else None,
            }, temporary)
            temporary.replace(args.checkpoint)
        write_json(args.output, payload)
        if task.task_id == 0 or (task.task_id + 1) % 10 == 0 or payload["status"] == "complete":
            print(f"{task.task_id + 1}/{len(stream)} accuracy={accuracy:.4f} "
                  f"elapsed={row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    run(parse_args())
