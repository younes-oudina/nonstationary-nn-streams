"""Uncropped MNIST. Isolate implementation alternatives from Figure 10 sweeps."""
import argparse
import hashlib
import json
import os
from statistics import mean

import numpy as np
import torch

from crop20 import settings, ROOT, build_stream, build_method, build_model

S = (.1, .3, .5, .6, .7, .8, .9, .95, 1.)
ETA = (.0001, .0005, .001, .005, .01, .05, .1, .5)
LR = (.0001, .0005, .001, .005, .01, .05, .1, .5, 1.)


def case(tag, p=.05, s=.6, eta=.1, lr=.1, variant="standard"):
    return dict(tag=tag, p=p, s=s, eta=eta, lr=lr, variant=variant)


LONG = [case("archive", .1), case("fig10"), case("small", .01),
        case("s05", s=.5), case("s08", s=.8),
        *[case(v, variant=v) for v in ("joint", "lecun", "sum", "reciprocal", "sqrt-s")]]
SCREEN = [case("grid", p, s, eta) for s in S for p in (.05, .01, .1)
          for eta in (ETA if p == .05 else (.1,))
          if not any((c["p"], c["s"], c["eta"]) == (p, s, eta)
                     for c in LONG if c["variant"] == "standard")]
SCREEN += [case("lr", lr=lr) for lr in LR if lr != .1]
JOBS = [[(c, seed, 20)] for seed in range(3) for c in LONG]
JOBS += [[(c, 0, 3) for c in SCREEN[i:i+5]] for i in range(0, len(SCREEN), 5)]


def project(grad, eta, variant, size):
    if variant == "joint":
        grad = grad.reshape(-1, 2).sum(1).repeat_interleave(2)
    if variant == "sum":
        grad = grad * size
    return (1 - eta * grad).clamp(0, 1)


def make_method(cfg, c, seed, device):
    cfg["optim"]["lr"] = c["lr"]
    model = build_model(cfg, seed, device)
    v = c["variant"]
    m = build_method("soft-reset", cfg, model, seed, retention_lr=c["eta"],
                     s=c["s"]**.5 if v == "sqrt-s" else c["s"], p=c["p"],
                     prior_sampler="lecun" if v == "lecun" else "gaussian")
    if v == "joint":
        names = list(m.params)
        assert all(w.endswith(".weight") and b == w[:-6]+"bias"
                   for w, b in zip(names[::2], names[1::2], strict=True))
    return m


def step(m, x, y, variant):
    if variant not in ("joint", "sum", "reciprocal"):
        return m.step(x, y)
    with torch.no_grad():
        pred = m.model(x)
    gamma = m.estimate_retention(x, y)
    if variant != "reciprocal":
        gamma = project(m.last_retention_grad, m.retention_lr, variant, len(y))
        m.update(x, y, gamma)
    else:
        rates = m.reset(gamma)
        grads = m.gradients(x, y)
        with torch.no_grad():
            for p, g, rate in zip(m.params.values(), grads, rates, strict=True):
                p.sub_((m.lr**2 / rate) * g)
    m.retention = gamma
    return pred


def train_task(m, task, variant):
    m.start_task()
    rows = []
    for x, y in task.batches():
        logits = step(m, x, y, variant)
        acc = (logits.argmax(1) == y).float().mean()
        rows.append(torch.cat((acc.view(1), m.retention, m.last_retention_grad)))
    values = torch.stack(rows).cpu().numpy()
    if not np.isfinite(values).all() or not all(torch.isfinite(p).all() for p in m.params.values()):
        raise FloatingPointError("Nonfinite parameters or retention gradients")
    gamma, grad = np.split(values[:, 1:], 2, axis=1)
    return dict(accuracy=values[:, 0], gamma=gamma, grad=grad)


def run(c, seed, tasks, device, index):
    cfg = settings("uncropped")
    cfg["stream"]["num_tasks"] = tasks
    m = make_method(cfg, c, seed, device)
    stream = build_stream(cfg, seed, device=device, download=False)
    out = ROOT.parent / "soft-audit" / f"{index:02}-{c['tag']}-{c['p']}-{c['s']}-{c['eta']}-{c['lr']}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    record = dict(case=c, seed=seed, config=cfg, names=list(m.params), effective_s=m.s,
                  job=os.getenv("SLURM_JOB_ID"), torch=str(torch.__version__), tasks=[],
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    print(out.name, flush=True)
    for task in stream:
        assert task.num_steps == 5530 and task.x.shape == (10000, 1, 28, 28)
        try:
            d = train_task(m, task, c["variant"])
        except FloatingPointError as exc:
            record.update(status="diverged", failure=str(exc), failed_task=task.task_id)
        else:
            assert len(d["accuracy"]) == 5530
            if tasks == 20:
                np.savez_compressed(out / f"{task.task_id:02}.npz", **d)
            a = float(d["accuracy"].mean(dtype=float))
            g = d["gamma"]
            record["tasks"].append(dict(task=task.task_id, online_accuracy=a,
                label_sha256=hashlib.sha256(task.y.cpu().numpy().tobytes()).hexdigest(),
                minimum=g.min(0).tolist(), first32=g[:32].mean(0).tolist(),
                interior=g[32:].mean(0).tolist(), first_layer_min_step=int(g[:,0].argmin())))
            record["mean"] = mean(t["online_accuracy"] for t in record["tasks"])
            record["status"] = "complete" if len(record["tasks"]) == tasks else "running"
        tmp = out / "partial.json"
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(out / "run.json")
        print(task.task_id, record["status"], record.get("mean"), flush=True)
        if record["status"] == "diverged":
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(JOBS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for c, seed, tasks in JOBS[args.index]:
        run(c, seed, tasks, "cuda", args.index)
