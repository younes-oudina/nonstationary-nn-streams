"""Hard Reset screening on two independent label tasks per seed."""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from probe_resets import ROOT, make_config, build_stream, build_model, build_method
from softresets.data.transforms import random_crop_batch


def cases():
    grid = []
    for split, labels, init, crop in itertools.product(
        ("test", "train"), ("uniform", "permute"), ("lecun", "pytorch_default"),
        ("fixed", "redraw")
    ):
        grid.append(dict(split=split, labels=labels, init=init, crop=crop,
                         lr=.1, variant="standard", epochs=100))
    for k in (0, 12):
        grid[k]["epochs"] = 400
    for lr in (.0001, .0005, .001, .005, .01, .05, .5, 1.):
        grid.append(dict(grid[0], lr=lr, epochs=100))
    for v in ("drop", "fresh", "center", "uncropped", "task-crop", "repeat-order"):
        grid.append(dict(grid[0], variant=v, epochs=100))
    return grid


def config(c):
    cfg = make_config("original", 2)
    cfg["data"]["split"] = c["split"]
    cfg["model"]["init"] = c["init"]
    cfg["optim"].update(name="sgd", lr=c["lr"])
    cfg["stream"].update(label_mode=c["labels"], crop_mode=c["crop"],
                         epochs_per_task=c["epochs"], drop_last=c["variant"] == "drop")
    if c["variant"] == "uncropped":
        cfg["stream"]["crop_size"] = None
    if c["variant"] in ("center", "task-crop"):
        cfg["stream"]["crop_mode"] = "redraw"  # defer transform to prepare()
    return cfg


def prepare(task, variant):
    if variant in ("center", "task-crop"):
        if variant == "center":
            task.x = task.x[:, :, 2:26, 2:26]
        else:
            rng = torch.Generator().manual_seed(70000 + 100 * task.seed + task.task_id)
            task.x = random_crop_batch(task.x, 24, rng)
        task.crop_size = None
    return task


def batches(task, repeat):
    if not repeat:
        yield from task.batches()
    else:
        for _ in range(task.epochs):
            # Restart the seeded generator at every epoch.
            yield from itertools.islice(task.batches(), task.num_steps // task.epochs)


def measure(method, task, repeat=False):
    method.start_task()
    assert all(torch.equal(value, method.initial[key])
               for key, value in method.model.state_dict().items())
    rows, sizes = [], []
    for x, y in batches(task, repeat):
        pred = method.step(x, y)
        with torch.no_grad():
            post = method.model(x)
            rows.append(torch.stack([(pred.argmax(1) == y).float().mean(),
                                     (post.argmax(1) == y).float().mean(),
                                     torch.nn.functional.cross_entropy(pred, y)]))
        sizes.append(len(y))
    values = torch.stack(rows).cpu().numpy()
    if not np.isfinite(values).all() or not all(torch.isfinite(p).all() for p in method.model.parameters()):
        raise FloatingPointError("nonfinite training trajectory")
    assert len(rows) == task.num_steps
    return dict(pre=values[:, 0], post=values[:, 1], loss=values[:, 2], size=np.array(sizes))


def summarize(data, epochs):
    pre = data["pre"]
    assert len(pre) % epochs == 0
    curve = pre.reshape(epochs, -1).mean(1, dtype=float)
    results = {}
    for e in (1, 50, 60, 70, 80, 100, 400):
        if e > epochs:
            continue
        n = len(pre) // epochs * e
        results[str(e)] = dict(online=float(curve[:e].mean()), last=float(curve[e-1]),
                               weighted=float(np.average(pre[:n], weights=data["size"][:n])),
                               post=float(data["post"][:n].mean(dtype=float)),
                               cumulative_error=float(n - pre[:n].sum(dtype=float)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(cases())))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "hard-audit")
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = cases()[args.index]
    cfg = config(c)
    out = args.out / f"{args.index:02}"
    out.mkdir(parents=True, exist_ok=True)
    print(c, flush=True)
    for seed in range(3):
        stream = build_stream(cfg, seed, device=args.device, download=False)
        for task in stream:
            model_seed = seed + (1000 * task.task_id if c["variant"] == "fresh" else 0)
            if task.task_id == 0 or c["variant"] == "fresh":
                model = build_model(cfg, model_seed, args.device)
                method = build_method("hard-reset", cfg, model, seed)
            prefix = out / f"s{seed}-t{task.task_id}"
            meta = dict(case=c, config=cfg, seed=seed, model_seed=model_seed, task=task.task_id,
                        torch=str(torch.__version__), job=os.getenv("SLURM_JOB_ID"),
                        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
            try:
                data = measure(method, prepare(task, c["variant"]), c["variant"] == "repeat-order")
                meta["metrics"] = summarize(data, c["epochs"])
                np.savez_compressed(prefix.with_suffix(".npz"), **data)
                print(prefix.name, meta["metrics"]["70"], flush=True)
            except FloatingPointError as exc:
                meta["failure"] = str(exc)
                print(prefix.name, str(exc), flush=True)
            tmp = prefix.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            tmp.replace(prefix.with_suffix(".json"))


if __name__ == "__main__":
    main()
