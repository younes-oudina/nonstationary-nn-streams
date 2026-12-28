"""Random-label MNIST and CIFAR-10 experiments, with synchronized per-task wall timing."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from softresets.config import REPO_ROOT, load_config
from softresets.data import build_stream
from softresets.metrics import OnlineAccuracy
from softresets.models import build_model
from softresets.one_backward import OneBackwardReset


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, choices=(20, 200), default=20)
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(REPO_ROOT / f"configs/random_label_{args.dataset}.yaml")
    cfg["stream"].update(num_tasks=args.tasks, epochs_per_task=70)
    cfg["model"]["init"] = "lecun"
    cfg["optim"]["lr"] = .1
    stream = build_stream(cfg, args.seed, device="cuda")
    model = build_model(cfg, args.seed, "cuda")
    method = OneBackwardReset(model, lr=cfg["optim"]["lr"], eta=args.eta)
    prefix = "oneback" if args.dataset == "mnist" else "cifar-oneback"
    folder = Path(f"results/diagnostics/{prefix}{args.tasks}") / os.getenv("SLURM_ARRAY_JOB_ID", "local")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"eta{args.eta:.3f}-seed{args.seed}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.cuda.synchronize()
    rows = []
    run = dict(method="one-backward", config=cfg, seed=args.seed, eta=args.eta,
               gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
               setup_seconds=perf_counter()-start, steps_per_task=stream.steps_per_task,
               parameter_names=list(method.params), tasks=rows, training_seconds=0.)

    def save(status):
        run.update(status=status, elapsed_seconds=perf_counter()-start)
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        temp.replace(out)

    save("running")
    print(out, run["gpu"], stream.steps_per_task, flush=True)
    for i in range(len(stream)):
        torch.cuda.synchronize()
        tick = perf_counter()
        task = stream.task(i)
        metric = OnlineAccuracy()
        method.start_task()
        strengths = []
        for x, y in task.batches():
            metric.update(method.step(x, y), y)
            strengths.append(method.strengths)
        torch.cuda.synchronize()
        seconds = perf_counter()-tick
        run["training_seconds"] += seconds
        values = torch.stack(strengths)
        if not values.isfinite().all() or not all(p.isfinite().all() for p in model.parameters()):
            run["failed_task"] = i
            save("nonfinite")
            raise FloatingPointError(f"Nonfinite values in task {i}")
        accuracy = metric.end_task()
        rows.append(dict(task=i, online_accuracy=accuracy, seconds=seconds,
                         mean_lambda=values.mean(0).tolist(),
                         reset_fraction=(values > 0).float().mean(0).tolist(),
                         clipped_fraction=(values == 1).float().mean(0).tolist()))
        run["mean_online_accuracy"] = sum(r["online_accuracy"] for r in rows) / len(rows)
        run["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        save("complete" if len(rows) == len(stream) else "running")
        print(f"task {i+1}: accuracy={accuracy:.5f} time={seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
