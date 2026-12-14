"""Learning methods: how the parameters are updated along the stream (Galashov et al. 2024).

All the methods have the same interface, so the experiment loop does not depend on them:

- ``start_task()`` is called at the start of each task (only Hard Reset uses it);
- ``step(x, y)`` predicts on a batch, then updates the model in place. It returns the
  predictions made *before* the update.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.func import functional_call
from torch.nn.functional import cross_entropy

from softresets.config import read_config


class OnlineSGD:
    """SGD with a fixed learning rate, one step per batch, never reset."""

    def __init__(self, model: nn.Module, *, lr: float) -> None:
        self.model = model
        self.optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    def start_task(self) -> None:
        """Nothing to do: online SGD ignores the task boundaries."""

    def step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        self.optimizer.zero_grad()
        cross_entropy(logits, y).backward()
        self.optimizer.step()
        return logits.detach()


class HardReset(OnlineSGD):
    """Online SGD restarted from the same initial parameters at each task."""

    def __init__(self, model: nn.Module, *, lr: float) -> None:
        super().__init__(model, lr=lr)
        self.initial = {name: p.detach().clone() for name, p in model.state_dict().items()}

    def start_task(self) -> None:
        self.model.load_state_dict(self.initial)


class L2Init(OnlineSGD):
    """Online SGD with the penalty ``l2_lambda * ||theta - theta_0||^2`` in the loss.

    It always pulls the parameters towards their initial values ``theta_0``, with the same
    strength at each step.
    """

    def __init__(self, model: nn.Module, *, lr: float, l2_lambda: float) -> None:
        super().__init__(model, lr=lr)
        if not (math.isfinite(l2_lambda) and l2_lambda >= 0):
            raise ValueError("l2_lambda must be finite and nonnegative")
        self.l2_lambda = l2_lambda
        self.initial = [p.detach().clone() for p in model.parameters()]

    def step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        penalty = sum(
            (p - p0).square().sum()
            for p, p0 in zip(self.model.parameters(), self.initial, strict=True)
        )
        self.optimizer.zero_grad()
        (cross_entropy(logits, y) + self.l2_lambda * penalty).backward()
        self.optimizer.step()
        return logits.detach()


class SoftReset:
    """Soft Reset with one update of the retention (Algorithm 1 with K = 1).

    At each batch, the parameters move towards their initial values, then take an SGD step.
    The strength of the move is learned from the batch, without the task boundaries. There is
    one retention coefficient ``gamma`` per parameter tensor, so separate ones for the weights
    and the biases: 1 keeps the parameters, 0 resets them.

    Args:
        lr: base learning rate of the parameters.
        retention_lr: learning rate of ``gamma``.
        s: ratio between the posterior and the prior standard deviations.
        prior_std: prior standard deviation around the initial parameters.
        seed: seed of the prior samples.
    """

    def __init__(
        self, model: nn.Module, *, lr: float, retention_lr: float, s: float,
        prior_std: float, seed: int,
    ) -> None:
        if not (math.isfinite(lr) and lr > 0):
            raise ValueError("lr must be finite and positive")
        if not (math.isfinite(retention_lr) and retention_lr >= 0):
            raise ValueError("retention_lr must be finite and nonnegative")
        if not (0 < s <= 1 and math.isfinite(prior_std) and prior_std >= 0):
            raise ValueError("require 0 < s <= 1 and a finite nonnegative prior_std")
        self.model = model
        self.lr, self.retention_lr, self.s, self.prior_std = lr, retention_lr, s, prior_std
        self.params = dict(model.named_parameters())
        self.initial = {name: p.detach().clone() for name, p in self.params.items()}
        first = next(iter(self.params.values()))
        self.generator = torch.Generator(device=first.device).manual_seed(seed)
        self.noise = first.new_empty(sum(p.numel() for p in self.params.values()))
        self.noise_chunks = self.noise.split([p.numel() for p in self.params.values()])
        self.retention = first.new_ones(len(self.params))  # gamma of the last step

    def start_task(self) -> None:
        """Nothing to do: Soft Reset is not told about the task boundaries."""

    def step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.model(x)
        self.retention = self.estimate_retention(x, y)
        self.update(x, y, self.retention)
        return logits

    def estimate_retention(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Take one projected gradient step from unit retention using one prior draw."""
        self.noise.normal_(std=self.prior_std, generator=self.generator)
        one = self.noise.new_ones(len(self.params), requires_grad=True)
        s_squared = self.s ** 2
        scale = (1 + one.square() * (s_squared - 1)).sqrt()
        sampled = {
            name: p.detach() + (1 - gamma) * (self.initial[name] - p.detach())
            + std * noise.view_as(p)
            for (name, p), gamma, std, noise in zip(
                self.params.items(), one.unbind(), scale.unbind(), self.noise_chunks, strict=True
            )
        }
        loss = cross_entropy(functional_call(self.model, sampled, (x,)), y)
        (grad,) = torch.autograd.grad(loss, one)
        return (1 - self.retention_lr * grad).clamp_(0, 1)

    def update(self, x: torch.Tensor, y: torch.Tensor, retention: torch.Tensor) -> None:
        """Move parameters first and evaluate the SGD gradient at the moved point."""
        with torch.no_grad():
            for (name, p), gamma in zip(self.params.items(), retention.unbind(), strict=True):
                p.lerp_(self.initial[name], 1 - gamma)
        loss = cross_entropy(self.model(x), y)
        grads = torch.autograd.grad(loss, tuple(self.params.values()))
        squared = retention.square()
        rates = self.lr * (squared + (1 - squared) / self.s**2)
        with torch.no_grad():
            for p, grad, rate in zip(self.params.values(), grads, rates.unbind(), strict=True):
                p.sub_(rate * grad)


METHODS = ("sgd", "hard-reset", "l2-init", "soft-reset")


def build_method(
    name: str,
    config: str | Path | dict[str, Any],
    model: nn.Module,
    seed: int = 0,
    *,
    s: float = 0.6,
    retention_lr: float = 0.1,
    p: float = 0.1,
    l2_lambda: float = 1e-3,
) -> OnlineSGD | HardReset | L2Init | SoftReset:
    """Build a method that trains ``model`` in place, with the ``optim`` section of a config.

    ``seed``, ``s``, ``retention_lr`` and ``p`` are only used by Soft Reset. Its prior standard
    deviation is ``p / sqrt(N)``, with ``N`` the width of the hidden layers (App. D.1, p = 0.1).
    The defaults of ``s`` and ``retention_lr`` are in the ranges of the paper, not tuned.

    ``l2_lambda`` is only used by L2 Init. Its default is the best value of the paper on
    random-label MNIST (Fig. 11), the only benchmark for which it gives one.
    """
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}, expected one of {METHODS}")
    cfg = read_config(config)
    if cfg["optim"]["name"] != "sgd":
        raise ValueError(f"unknown optimizer {cfg['optim']['name']!r}, expected 'sgd'")
    lr = cfg["optim"]["lr"]
    if name == "sgd":
        return OnlineSGD(model, lr=lr)
    if name == "hard-reset":
        return HardReset(model, lr=lr)
    if name == "l2-init":
        return L2Init(model, lr=lr, l2_lambda=l2_lambda)
    if cfg["model"]["type"] != "mlp":
        raise NotImplementedError("the prior of Soft Reset is only defined for the MLP")
    prior_std = p / cfg["model"]["hidden_sizes"][0] ** 0.5
    return SoftReset(
        model, lr=lr, retention_lr=retention_lr, s=s, prior_std=prior_std, seed=seed
    )
