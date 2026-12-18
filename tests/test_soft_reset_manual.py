"""Independent chain-rule check of Algorithm 1 on the random-label MNIST MLP."""
from pathlib import Path

import torch
from torch.nn.functional import linear

from softresets.config import load_config
from softresets.models import build_model
from softresets.optim import build_method


def test_soft_reset_mlp_chain_rule():
    """Differentiate the sampled loss by hand, including the noise-scale derivative."""
    cfg = load_config(Path(__file__).parents[1] / "configs/random_label_mnist.yaml")
    cfg["model"]["init"] = "lecun"
    model = build_model(cfg, seed=7).double()
    method = build_method("soft-reset", cfg, model, seed=9)
    rng = torch.Generator().manual_seed(11)
    noise_rng = torch.Generator().manual_seed(9)
    initial = [p.detach().clone() for p in model.parameters()]
    theta = [p.clone() for p in initial]

    def forward_backward(params, x, y):
        # Manual backpropagation for the four hidden ReLU layers and output head.
        inputs = []
        for i in range(0, 10, 2):
            inputs.append(x)
            x = linear(x, params[i], params[i + 1])
            if i < 8:
                x = x.relu()
        delta = x.softmax(dim=1)
        delta[torch.arange(len(y)), y] -= 1
        delta /= len(y)
        grads = []
        for i in reversed(range(5)):
            grads[:0] = [delta.T @ inputs[i], delta.sum(0)]
            if i:
                delta = (delta @ params[2 * i]) * (inputs[i] > 0)
        return x, grads

    resets = 0
    for size in (128, 128, 16, 128):
        x = torch.rand(size, 576, dtype=torch.float64, generator=rng)
        y = torch.randint(0, 10, (size,), generator=rng)
        before, _ = forward_backward(theta, x, y)
        sizes = [p.numel() for p in theta]
        draw = torch.empty(sum(sizes), dtype=x.dtype).normal_(std=0.1 / 16, generator=noise_rng)
        eps = [e.view_as(p) for e, p in zip(draw.split(sizes), theta, strict=True)]
        s = 0.6
        sampled = [p + s * e for p, e in zip(theta, eps, strict=True)]
        _, grad = forward_backward(sampled, x, y)
        # At gamma=1, d sqrt(1 + gamma²(s² - 1)) / d gamma = (s² - 1)/s.
        dloss = torch.stack([
            (g * (p - p0 + (s**2 - 1) / s * e)).sum()
            for g, p, p0, e in zip(grad, theta, initial, eps, strict=True)
        ])
        gamma = (1 - 0.1 * dloss).clamp(0, 1)
        resets += int((gamma < 1).sum())
        moved = [
            g * p + (1 - g) * p0 for g, p, p0 in zip(gamma, theta, initial, strict=True)
        ]
        _, grad = forward_backward(moved, x, y)
        theta = [
            p - 0.1 * (g**2 + (1 - g**2) / s**2) * d
            for p, g, d in zip(moved, gamma, grad, strict=True)
        ]
        logits = method.step(x, y)
        for actual, expected in zip(
            [logits, method.retention, *model.parameters()], [before, gamma, *theta], strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    assert resets > 0
