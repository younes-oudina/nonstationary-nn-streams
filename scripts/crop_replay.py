"""Matched cropped runs and counterfactual task-four replays."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from crop20 import ROOT, build_stream, build_model, build_method, settings
from soft_audit import case, make_method

MODES = ("hard", "original", "figure10", "small-step")
GRID = list(itertools.product(("fixed", "redraw"), MODES, range(3)))
GRID += list(itertools.product(("fixed", "uncropped"), ("replay",), range(3)))


def measure(method, task, soft):
    method.start_task()
    scores, sizes, retention, gradients = [], [], [], []
    for x, y in task.batches():
        logits = method.step(x, y)
        scores.append((logits.argmax(1) == y).float().mean())
        sizes.append(len(y))
        if soft:
            retention.append(method.retention)
            gradients.append(method.last_retention_grad)
    result = dict(accuracy=torch.stack(scores).cpu().numpy(), size=np.array(sizes))
    if soft:
        result.update(gamma=torch.stack(retention).cpu().numpy(),
                      grad=torch.stack(gradients).cpu().numpy())
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError("Nonfinite trace")
    if not all(torch.isfinite(p).all() for p in method.model.parameters()):
        raise FloatingPointError("Nonfinite parameters")
    assert len(scores) == task.num_steps
    return result


def save_task(out, name, task, method, soft):
    arrays = measure(method, task, soft)
    tmp = out / (name + ".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out / (name + ".npz"))
    scores = arrays["accuracy"]
    print(name, "label_sha256", hashlib.sha256(task.y.cpu().numpy().tobytes()).hexdigest(),
          "first epoch", scores[:79].mean(), "task", scores.mean(), flush=True)


def run(index, device, out_root):
    crop, mode, seed = GRID[index]
    cfg = settings("uncropped" if crop == "uncropped" else "fixed")
    if crop == "redraw":
        cfg["stream"]["crop_mode"] = "redraw"
    if mode == "replay":
        cfg["stream"]["num_tasks"] = 4
    c = case(mode, p=.1 if mode == "original" else .05,
             s=.5 if mode in ("small-step", "replay") else .6,
             eta=.001 if mode in ("small-step", "replay") else .1)
    stream = build_stream(cfg, seed, device=device, download=False)
    method = (build_method("hard-reset", cfg, build_model(cfg, seed, device), seed)
              if mode == "hard" else make_method(cfg, c, seed, device))
    out = out_root / f"{crop}-{mode}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "meta.json").write_text(json.dumps(dict(crop=crop, mode=mode, seed=seed, config=cfg,
        case=c, names=list(dict(method.model.named_parameters())), torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device=="cuda" else None), indent=2))
    for task in stream:
        if mode != "replay" or task.task_id < 3:
            save_task(out, f"task-{task.task_id+1:02}", task, method, mode != "hard")
            continue
        checkpoint = dict(model={k: v.detach().clone() for k,v in method.model.state_dict().items()},
                          prior_rng=method.generator.get_state(), cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None)
        torch.save(checkpoint, out / "before-task04.pt")
        save_task(out, "task-04-learned", task, method, True)
        for label, gamma in (("partial", .4), ("hard", 0.)):
            method.model.load_state_dict(checkpoint["model"])
            torch.set_rng_state(checkpoint["cpu_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"])
            method.generator.set_state(checkpoint["prior_rng"])
            with torch.no_grad():
                for name, p in method.params.items():
                    p.copy_(method.initial[name] if gamma == 0 else
                            torch.lerp(method.initial[name], p, gamma))
            sgd = build_method("sgd", cfg, method.model, seed)
            save_task(out, f"task-04-{label}", task, sgd, False)
    (out / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(GRID)))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "crop-replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.index, args.device, args.out)
