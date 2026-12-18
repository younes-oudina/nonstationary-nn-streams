"""Causal retention windows, periodic resets and fixed-state variance probes."""
import argparse
from collections import deque
import json

import numpy as np
import torch

from probe_drift import ROOT, build_method, build_model, build_stream, make_config, schedule

CASES = {"base": (1, 1), "every10": (10, 1), "every50": (50, 1),
         "every100": (100, 1), "window4": (1, 4), "window8": (1, 8)}


def variance_probe(m, task, seed, batches=32, draws=8):
    """Nested sampling at fixed weights. Keep the training RNG untouched."""
    rng = torch.Generator().manual_seed(seed)
    state = m.generator.get_state()
    previous = getattr(m, "last_retention_grad", None)
    samples = []
    try:
        m.generator.manual_seed(seed + 1000000)
        for _ in range(batches):
            ids = torch.randperm(len(task.y), generator=rng)[:task.batch_size].to(task.y.device)
            x, y = task.x[ids].flatten(1), task.y[ids]
            row = []
            for _ in range(draws):
                m.estimate_retention(x, y)
                row.append(m.last_retention_grad)
            samples.append(torch.stack(row))
    finally:
        m.generator.set_state(state)
        m.last_retention_grad = previous
    raw = torch.stack(samples).cpu().numpy()
    z = raw.astype(float)
    noise = z.var(1, ddof=1).mean(0)
    # Unbiased estimate can be negative with finite samples.
    batch = z.mean(1).var(0, ddof=1) - noise / draws
    return dict(probe=raw, prior_var=noise, batch_var=batch)


def step(m, x, y, history, index, period):
    with torch.no_grad():
        pred = m.model(x)
    history.append((x, y))
    if index % period == 0:
        a, b = (x, y) if len(history) == 1 else tuple(torch.cat(t) for t in zip(*history))
        gamma = m.estimate_retention(a, b)
        grad, count = m.last_retention_grad, len(b)
    else:
        gamma = torch.ones_like(m.retention)
        grad, count = torch.zeros_like(gamma), 0
    m.retention = gamma
    m.update(x, y, gamma)
    return (pred.argmax(1) == y).float().mean(), gamma, grad, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stationary", "single"])
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = make_config("original", 10)
    stream = build_stream(cfg, args.seed, device=args.device, download=False)
    model = build_model(cfg, args.seed, args.device)
    m = build_method("soft-reset", cfg, model, args.seed, s=.6, retention_lr=.1, p=.1)
    period, width = CASES[args.case]
    out = ROOT.parent / "frequency" / f"{args.mode}-{args.case}-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args), config=cfg, period=period, width=width, names=list(m.params),
                torch=str(torch.__version__), s=m.s, eta=m.retention_lr, prior_std=m.prior_std,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    history = deque(maxlen=width)
    index = 0
    for task in schedule(stream, args.mode):
        m.start_task()
        data = {}
        if args.case == "base":
            data = variance_probe(m, task, 10000 + args.seed * 100 + task.task_id)
        rows, sizes, counts = [], [], []
        for x, y in task.batches():
            acc, gamma, grad, n = step(m, x, y, history, index, period)
            rows.append(torch.cat([acc.view(1), gamma, grad]))
            sizes.append(len(y))
            counts.append(n)
            index += 1
        values = torch.stack(rows).cpu().numpy()
        gamma, grad = np.split(values[:, 1:], 2, axis=1)
        data.update(accuracy=values[:, 0], size=np.array(sizes), retention_size=np.array(counts),
                    gamma=gamma, grad=grad, zeros=(gamma == 0).sum(0),
                    neg_log_positive=-np.log(np.where(gamma > 0, gamma, 1).astype(float)).sum(0))
        if not all(np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(task.task_id)
        tmp = out / "partial.npz"
        np.savez_compressed(tmp, **data)
        tmp.replace(out / f"{task.task_id:02}.npz")
        print(task.task_id, data["accuracy"].mean(), data["neg_log_positive"])


if __name__ == "__main__":
    main()
