"""Regression tests for the one-step update and the retention estimator."""

import copy

import torch
from torch.nn.functional import cross_entropy

from softresets.optim import SoftReset


def setup_models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = torch.nn.Linear(3, 2).double()
    x = torch.tensor([[2., -1., 3.], [-1., 2., 1.]], dtype=torch.float64)
    y = torch.tensor([0, 1])
    method = SoftReset(model, lr=0.1, retention_lr=0.2, s=0.5, prior_std=0.05, seed=2)
    with torch.no_grad():
        model.weight[0].add_(0.4)
        model.bias.sub_(0.2)
    return model, method, x, y


def test_unit_retention_is_sgd():
    model, soft, x, y = setup_models()
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(reference.parameters(), lr=soft.lr)
    cross_entropy(reference(x), y).backward()
    optimizer.step()

    soft.update(x, y, torch.ones(2, dtype=x.dtype))

    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_update_uses_gradient_after_interpolation_and_tensor_specific_rate():
    model, soft, x, y = setup_models()
    expected = copy.deepcopy(model)
    retention = x.new_tensor([0.3, 0.8])
    with torch.no_grad():
        for (name, p), gamma in zip(expected.named_parameters(), retention, strict=True):
            p.copy_(gamma * p + (1 - gamma) * soft.initial[name])
    cross_entropy(expected(x), y).backward()
    with torch.no_grad():
        for p, gamma in zip(expected.parameters(), retention, strict=True):
            p.sub_(soft.lr * (gamma**2 + (1 - gamma**2) / soft.s**2) * p.grad)

    soft.update(x, y, retention)

    for actual, want in zip(model.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(actual, want)


def test_retention_step_matches_finite_differences():
    model, soft, x, y = setup_models()
    current = {name: p.clone() for name, p in model.named_parameters()}
    actual = soft.estimate_retention(x, y)

    def loss(gamma):
        params = []
        for (name, p), g, noise in zip(
            current.items(), gamma, soft.noise_chunks, strict=True
        ):
            scale = (1 - g**2 + g**2 * soft.s**2).sqrt()
            params.append(g * p + (1 - g) * soft.initial[name] + scale * noise.view_as(p))
        return cross_entropy(torch.nn.functional.linear(x, *params), y)

    one = torch.ones_like(actual)
    perturbations = torch.eye(len(actual), dtype=x.dtype) * 1e-5
    gradient = torch.stack(
        [(loss(one + delta) - loss(one - delta)) / (2e-5) for delta in perturbations]
    )
    torch.testing.assert_close(actual, (one - soft.retention_lr * gradient).clamp(0, 1))
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, current[name])
        assert p.grad is None
