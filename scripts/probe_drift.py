"""Measure spurious resets and recovery from one random-label change."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from probe_resets import make_config, build_stream, build_model, build_method, ROOT

POLICIES = ("soft", "sgd", "frozen", "no-noise", "mc4", "mc8", "mc16")


def schedule(stream, mode):
    a, b = stream.labels(0), stream.labels(1)
    for task in stream:
        task.y = b if mode == "single" and task.task_id >= 5 else a
        yield task


def estimate(m, x, y, policy):
    assert m.gamma_steps == 1
    n = int(policy[2:]) if policy.startswith("mc") else 1
    samples = []
    for _ in range(n):
        gamma = m.estimate_retention(x, y)
        samples.append(m.last_retention_grad)
    draws = torch.stack(samples)
    if n > 1:
        gamma = (1 - m.retention_lr * draws.mean(0)).clamp(0, 1)
    if policy == "frozen":
        gamma = torch.ones_like(gamma)
    return draws, gamma


def block(task, m, policy, initial):
    rows, sizes, gradients, applied = [], [], [], []
    for x, y in task.batches():
        sizes.append(len(y))
        if policy == "sgd":
            logits = m.step(x, y)
            after = cross_entropy(logits, y)
        else:
            with torch.no_grad():
                logits = m.model(x)
            raw, gamma = estimate(m, x, y, policy)
            gradients.append(raw)
            applied.append(gamma)
            m.retention = gamma
            m.update(x, y, gamma)
            after = m.loss_after_reset
        rows.append(torch.stack([(logits.argmax(1) == y).float().mean(),
                                 cross_entropy(logits, y), after]))
    acc, before, after = torch.stack(rows).cpu().numpy().T
    dist = torch.stack([(p.detach()-p0).norm() for p, p0 in
                        zip(m.model.parameters(), initial, strict=True)])
    data = dict(size=np.array(sizes), accuracy=acc, loss_before=before,
                loss_after_reset=after, distance_end=dist.cpu().numpy())
    if gradients:
        data.update(grad=torch.stack(gradients).cpu().numpy(),
                    gamma=torch.stack(applied).cpu().numpy())
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError(task.task_id)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stationary", "single"])
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = make_config("original", 10)
    stream = build_stream(cfg, args.seed, device=args.device, download=False)
    model = build_model(cfg, args.seed, args.device)
    initial = [p.detach().clone() for p in model.parameters()]
    name = "sgd" if args.policy == "sgd" else "soft-reset"
    m = build_method(name, cfg, model, args.seed, s=.6, retention_lr=.1, p=.1)
    if name == "soft-reset":
        if args.policy == "no-noise":
            m.prior_std = 0.
        # Observe the forward pass used for SGD after the real reset.
        original = m.gradients
        def gradients(x, y):
            with torch.no_grad():
                m.loss_after_reset = cross_entropy(model(x), y)
            return original(x, y)
        m.gradients = gradients
    out = ROOT.parent / "drift" / f"{args.mode}-{args.policy}-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args), config=cfg, names=list(dict(model.named_parameters())),
                torch=str(torch.__version__), s=.6, eta=.1, prior_std=getattr(m,"prior_std",None))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    for task in schedule(stream, args.mode):
        m.start_task()
        data = block(task, m, args.policy, initial)
        tmp = out / "partial.npz"
        np.savez_compressed(tmp, **data)
        tmp.replace(out / f"{task.task_id:02}.npz")
        print(task.task_id, data["accuracy"].mean(), data["loss_before"].mean())


if __name__ == "__main__":
    main()
