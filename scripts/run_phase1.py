"""Run one method on one benchmark and save its results, task by task, in a JSON file.

    python scripts/run_phase1.py random_label_mnist soft-reset --seed 0 --device cuda

The parameters come from configs/<benchmark>.yaml. The state is saved after each task next to
the JSON file (.ckpt): run the same command again to resume an interrupted run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from softresets.config import REPO_ROOT, load_config
from softresets.data import build_stream
from softresets.metrics import OnlineAccuracy
from softresets.models import INITS, build_model
from softresets.optim import (
    GAMMA_STEPS,
    METHODS,
    L2Init,
    SoftReset,
    SoftResetProximal,
    build_method,
)

BENCHMARKS = ("permuted_mnist", "random_label_mnist", "random_label_cifar10")
SWITCH_BATCHES = 32  # the retention is saved for the first batches of each task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tasks", type=int, help="number of tasks, for a short run")
    parser.add_argument("--epochs", type=int, help="epochs per task, instead of the config")
    parser.add_argument(
        "--drop-last", action="store_true",
        help="random labels only: omit each epoch's partial batch after reshuffling",
    )
    parser.add_argument("--init", choices=INITS, help="initialisation, instead of the config")
    parser.add_argument("--lr", type=float, help="learning rate, instead of the config")
    parser.add_argument("--prior-sampler", choices=("gaussian", "lecun"), default="gaussian",
                        help="noise for estimating retention, independent of --init")
    parser.add_argument("--s", type=float, default=0.6, help="Soft Resets only")
    parser.add_argument("--retention-lr", type=float, help="Soft Resets only")
    parser.add_argument("--p", type=float, default=0.1, help="Soft Resets only")
    parser.add_argument(
        "--gamma-steps", type=int,
        help="Soft Resets only: steps on gamma per batch (K_gamma), default 1, or 10 for Proximal",
    )
    parser.add_argument(
        "--prox-lambda", type=float, default=0.01, help="Soft Reset Proximal only"
    )
    parser.add_argument("--l2-lambda", type=float, default=1e-3, help="L2 Init only")
    parser.add_argument(
        "--output", type=Path,
        help="default: results/phase1/<benchmark>-<init>/<method>-<seed>.json",
    )
    return parser.parse_args()


def run_task(task, method) -> dict:
    """Run a method on one task and return its row of results."""
    metric = OnlineAccuracy()
    retention = []
    method.start_task()
    for x, y in task.batches():
        metric.update(method.step(x, y), y)
        if isinstance(method, SoftReset):
            retention.append(method.retention)
    if not all(p.isfinite().all() for p in method.model.parameters()):
        raise FloatingPointError(f"the parameters diverged in task {task.task_id}")
    row = {"task": task.task_id, "online_accuracy": metric.end_task()}
    if retention:
        first = retention[:SWITCH_BATCHES]
        row["retention_min"] = torch.stack(retention).amin(dim=0).tolist()
        row["retention_boundary"] = {
            "batch": list(range(len(first))), "values": torch.stack(first).tolist()
        }
    return row


def main() -> None:
    args = parse_args()
    cfg = load_config(REPO_ROOT / "configs" / f"{args.benchmark}.yaml")
    if args.drop_last:
        if cfg["stream"]["type"] != "random_label":
            raise SystemExit("--drop-last is supported only for random-label benchmarks")
        cfg["stream"]["drop_last"] = True
    if args.tasks is not None:
        cfg["stream"]["num_tasks"] = args.tasks
    if args.epochs is not None:
        cfg["stream"]["epochs_per_task"] = args.epochs
    if args.lr is not None:
        cfg["optim"]["lr"] = args.lr
    if args.init is not None:
        cfg["model"]["init"] = args.init

    torch.set_num_threads(1)  # faster than several threads for these small networks
    stream = build_stream(cfg, args.seed, device=args.device)
    model = build_model(cfg, args.seed, args.device)
    method = build_method(
        args.method, cfg, model, args.seed,
        s=args.s, retention_lr=args.retention_lr, p=args.p, prior_sampler=args.prior_sampler,
        gamma_steps=args.gamma_steps,
        prox_lambda=args.prox_lambda, l2_lambda=args.l2_lambda,
    )
    run = {
        "benchmark": args.benchmark, "method": args.method, "seed": args.seed, "config": cfg,
        "device": args.device, "steps_per_task": stream.steps_per_task,
    }
    if isinstance(method, L2Init):
        run["l2_init"] = {"l2_lambda": method.l2_lambda}
    if isinstance(method, SoftReset):
        run["soft_reset"] = {
            "s": method.s, "retention_lr": method.retention_lr, "prior_std": method.prior_std,
            "parameter_names": list(method.params),
        }
        # Preserve default metadata for existing Gaussian checkpoints.
        if args.prior_sampler == "lecun":
            del run["soft_reset"]["prior_std"]
            run["soft_reset"].update(prior_sampler="lecun", p=args.p)
    # Only a non-default K_gamma is saved, so that the existing checkpoints can still resume.
    custom_gamma_steps = (
        isinstance(method, SoftReset) and method.gamma_steps != GAMMA_STEPS[args.method]
    )
    if custom_gamma_steps:
        run["soft_reset"]["gamma_steps"] = method.gamma_steps
    if isinstance(method, SoftResetProximal):
        run["soft_reset"] |= {
            "gamma_steps": method.gamma_steps, "theta_steps": method.theta_steps,
            "prox_lambda": method.prox_lambda,
        }

    folder = REPO_ROOT / "results" / "phase1" / f"{args.benchmark}-{cfg['model']['init']}"
    if args.prior_sampler == "lecun":
        folder = folder.with_name(folder.name + "-prior-lecun")
    if cfg["stream"].get("drop_last", False):
        folder = folder.with_name(folder.name + "-drop-last")
    if custom_gamma_steps:
        folder = folder.with_name(folder.name + f"-gamma-steps{method.gamma_steps}")
    output = args.output or folder / f"{args.method}-{args.seed}.json"
    checkpoint = output.with_suffix(".ckpt")
    rows = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise SystemExit(f"{checkpoint} comes from a run with other parameters")
        rows = state["rows"]
        model.load_state_dict(state["model"])
        if isinstance(method, SoftReset):
            method.generator.set_state(state["generator"])
        print(f"resuming at task {len(rows)}")
    elif output.exists():
        raise SystemExit(f"{output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)

    start = perf_counter() - (rows[-1]["seconds"] if rows else 0.0)
    for task_id in range(len(rows), len(stream)):
        row = run_task(stream.task(task_id), method)
        row["seconds"] = perf_counter() - start
        rows.append(row)
        save(output, checkpoint, run, rows, method, done=len(rows) == len(stream))
        if task_id % 10 == 0 or len(rows) == len(stream):
            print(f"task {task_id:3d}: A_t = {row['online_accuracy']:.3f} "
                  f"({row['seconds']:.0f}s)", flush=True)


def save(output: Path, checkpoint: Path, run: dict, rows: list, method, done: bool) -> None:
    """Save the results, and the state needed to resume unless the run is done."""
    accuracies = [row["online_accuracy"] for row in rows]
    results = {
        **run,
        "status": "complete" if done else "in_progress",
        "mean_online_accuracy": sum(accuracies) / len(rows),
        "cumulative_error": run["steps_per_task"] * sum(1 - a for a in accuracies),
        "tasks": rows,
    }
    # Write to a temporary file first: an interruption cannot leave a truncated file.
    temporary = output.with_suffix(".tmp")
    if not done:
        state = {"run": run, "rows": rows, "model": method.model.state_dict()}
        if isinstance(method, SoftReset):
            state["generator"] = method.generator.get_state()
        torch.save(state, temporary)
        temporary.replace(checkpoint)
    temporary.write_text(json.dumps(results, indent=1) + "\n")
    temporary.replace(output)
    if done:
        checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
