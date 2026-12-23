"""Sanity checks on the learning methods (synthetic data)."""

import copy
from pathlib import Path

import pytest
import torch
from torch.nn.functional import cross_entropy

from softresets.config import load_config
from softresets.models import build_model, input_shape
from softresets.optim import METHODS, SoftReset, SoftResetProximal, build_method

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def setup():
    cfg = load_config(CONFIGS / "permuted_mnist.yaml")
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(16, 784, generator=g), torch.randint(0, 10, (16,), generator=g)
    return cfg, build_model(cfg, seed=0), x, y


# --- All the methods ---


@pytest.mark.parametrize("name", METHODS)
def test_step_returns_the_predictions_before_the_update(setup, name):
    cfg, model, x, y = setup
    before = model(x).detach()
    logits = build_method(name, cfg, model).step(x, y)
    assert torch.equal(logits, before) and not logits.requires_grad
    assert not torch.equal(model(x), before)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_methods_learn_a_batch(path, name):
    model = build_model(path)
    if name.startswith("soft-reset") and load_config(path)["model"]["type"] != "mlp":
        with pytest.raises(NotImplementedError):
            build_method(name, path, model)
        return
    g = torch.Generator().manual_seed(0)
    x = torch.rand(16, *input_shape(path), generator=g)
    y = torch.randint(0, 10, (16,), generator=g)
    method = build_method(name, path, model)
    batches = 10 if name == "soft-reset-proximal" else 100  # it takes 10 steps per batch
    losses = [cross_entropy(method.step(x, y), y).item() for _ in range(batches)]
    assert losses[-1] < losses[0]


def test_unknown_names(setup):
    cfg, model, _, _ = setup
    with pytest.raises(ValueError):
        build_method("nope", cfg, model)
    cfg["optim"]["name"] = "nope"
    with pytest.raises(ValueError):
        build_method("sgd", cfg, model)


# --- Online SGD and Hard Reset ---


def test_online_sgd_is_plain_gradient_descent(setup):
    cfg, model, x, y = setup
    cfg["optim"]["lr"] = 0.05
    reference = copy.deepcopy(model)
    method = build_method("sgd", cfg, model)
    for _ in range(3):  # several steps: no momentum, no accumulated gradient
        grads = torch.autograd.grad(cross_entropy(reference(x), y), list(reference.parameters()))
        with torch.no_grad():
            for p, grad in zip(reference.parameters(), grads, strict=True):
                p -= 0.05 * grad
        method.start_task()  # ignored by online SGD
        method.step(x, y)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_only_hard_reset_uses_the_task_boundaries(setup):
    cfg, model, x, y = setup
    initial = [p.detach().clone() for p in model.parameters()]
    for name in METHODS:
        net = copy.deepcopy(model)
        method = build_method(name, cfg, net)
        for _ in range(2):  # the initial values must not be modified by the training
            method.step(x, y)
            method.start_task()
            same = all(torch.equal(p, q) for p, q in zip(net.parameters(), initial, strict=True))
            assert same == (name == "hard-reset")


# --- L2 Init ---


def test_l2_init_pulls_towards_the_initial_parameters(setup):
    cfg, model, x, y = setup
    initial = [p.detach().clone() for p in model.parameters()]
    reference = copy.deepcopy(model)
    method = build_method("l2-init", cfg, model, l2_lambda=0.5)
    for _ in range(3):  # the penalty is zero at the first step
        grads = torch.autograd.grad(cross_entropy(reference(x), y), list(reference.parameters()))
        with torch.no_grad():
            for p, p0, grad in zip(reference.parameters(), initial, grads, strict=True):
                p -= method.optimizer.defaults["lr"] * (grad + 2 * 0.5 * (p - p0))
        method.step(x, y)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_l2_init_without_penalty_is_online_sgd(setup):
    cfg, model, x, y = setup
    reference = copy.deepcopy(model)
    l2, sgd = build_method("l2-init", cfg, model, l2_lambda=0), build_method("sgd", cfg, reference)
    for _ in range(3):
        l2.step(x, y)
        sgd.step(x, y)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        assert torch.equal(p, q)


# --- Soft Reset ---


def test_soft_reset_prior_follows_the_width(setup):
    cfg, model, _, _ = setup
    method = build_method("soft-reset", cfg, model, s=0.3, retention_lr=0.01)
    assert method.prior_std == 0.1 / 256**0.5
    assert (method.lr, method.s, method.retention_lr) == (0.1, 0.3, 0.01)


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


@pytest.mark.parametrize("gamma_steps", [1, 3])
@pytest.mark.parametrize("theta_steps", [1, 4])
def test_soft_resets_follow_the_algorithms_of_the_paper(gamma_steps, theta_steps):
    """Compare with a literal transcription of Algorithm 1 (theta_steps = 1) and 3."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 2).double()
    lr, eta, s, prior_std, lam = 0.1, 0.2, 0.5, 0.05, 0.3
    kwargs = {
        "lr": lr, "retention_lr": eta, "s": s, "prior_std": prior_std, "seed": 2,
        "gamma_steps": gamma_steps,
    }
    if theta_steps == 1:
        method = SoftReset(model, **kwargs)
    else:
        method = SoftResetProximal(model, theta_steps=theta_steps, prox_lambda=lam, **kwargs)
    theta_0 = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():  # away from the initial values, so that the resets matter
        model.weight.add_(torch.tensor([[2.0], [-2.0]]))
        model.bias.sub_(1.0)
    theta = [p.detach().clone() for p in model.parameters()]
    noise_rng = torch.Generator().manual_seed(2)
    data_rng = torch.Generator().manual_seed(3)

    def loss(params):
        return cross_entropy(torch.nn.functional.linear(x, *params), y)

    resets = 0
    for _ in range(4):
        x = torch.randn(8, 3, dtype=torch.float64, generator=data_rng)
        y = torch.randint(0, 2, (8,), generator=data_rng)
        gamma = torch.ones(2, dtype=torch.float64)
        for _ in range(gamma_steps):
            noise = torch.empty(8, dtype=torch.float64).normal_(std=prior_std, generator=noise_rng)
            noise = [noise[:6].view(2, 3), noise[6:]]
            gamma = gamma.detach().requires_grad_()
            log_likelihood = -loss([
                g * p + (1 - g) * p0 + e * (1 - g**2 + g**2 * s**2).sqrt()
                for g, p, p0, e in zip(gamma, theta, theta_0, noise, strict=True)
            ])
            (grad,) = torch.autograd.grad(log_likelihood, gamma)
            gamma = (gamma + eta * grad).clamp(0, 1).detach()
        r = gamma**2 + (1 - gamma**2) / s**2
        target = [g * p + (1 - g) * p0 for g, p, p0 in zip(gamma, theta, theta_0, strict=True)]
        theta = target
        for _ in range(theta_steps):
            theta = [p.detach().requires_grad_() for p in theta]
            penalty = sum(
                ((p - t) ** 2).sum() / k for p, t, k in zip(theta, target, r, strict=True)
            )
            grads = torch.autograd.grad(loss(theta) + lam / 2 * penalty, theta)
            theta = [p.detach() - lr * k * g for p, k, g in zip(theta, r, grads, strict=True)]

        method.step(x, y)
        torch.testing.assert_close(method.retention, gamma)
        for p, want in zip(model.parameters(), theta, strict=True):
            torch.testing.assert_close(p, want)
        resets += int((gamma < 1).sum())
    assert resets > 0


def test_soft_reset_proximal_settings_of_the_paper(setup):
    cfg, model, _, _ = setup
    method = build_method("soft-reset-proximal", cfg, model)
    assert (method.gamma_steps, method.theta_steps, method.retention_lr) == (10, 10, 1e-4)
    assert build_method("soft-reset", cfg, model).gamma_steps == 1


def test_gamma_steps_can_be_changed(setup):
    cfg, model, _, _ = setup
    assert build_method("soft-reset", cfg, model, gamma_steps=5).gamma_steps == 5
    assert build_method("soft-reset-proximal", cfg, model, gamma_steps=3).gamma_steps == 3
