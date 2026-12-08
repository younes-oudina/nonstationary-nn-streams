"""One-step automatic Soft Reset (Galashov et al., Algorithm 1)."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.func import functional_call
from torch.nn.functional import cross_entropy


class SoftReset:
    """One retention coefficient per parameter tensor, including separate biases."""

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
