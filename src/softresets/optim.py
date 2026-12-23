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
    """Soft Reset (Algorithm 1). "Soft Reset" in the figures of the paper has one gamma step.

    At each batch, the parameters move towards their initial values, then take an SGD step.
    The strength of the move is learned from the batch, without the task boundaries. There is
    one retention coefficient ``gamma`` per parameter tensor, so separate ones for the weights
    and the biases: 1 keeps the parameters, 0 resets them.

    Args:
        lr: base learning rate of the parameters.
        retention_lr: learning rate of ``gamma``.
        s: ratio between the posterior and the prior standard deviations.
        prior_std: prior standard deviation around the initial parameters.
        lecun_scale: if given, use scaled LeCun draws instead of fixed prior_std.
        seed: seed of the prior samples.
        gamma_steps: gradient steps on ``gamma`` at each batch (K_gamma).
    """

    def __init__(
        self, model: nn.Module, *, lr: float, retention_lr: float, s: float,
        prior_std: float, seed: int, gamma_steps: int = 1, lecun_scale: float | None = None,
    ) -> None:
        if not (math.isfinite(lr) and lr > 0):
            raise ValueError("lr must be finite and positive")
        if not (math.isfinite(retention_lr) and retention_lr >= 0):
            raise ValueError("retention_lr must be finite and nonnegative")
        if not (0 < s <= 1 and math.isfinite(prior_std) and prior_std >= 0):
            raise ValueError("require 0 < s <= 1 and a finite nonnegative prior_std")
        if gamma_steps < 1:
            raise ValueError("gamma_steps must be positive")
        self.model = model
        self.lr, self.retention_lr, self.s, self.prior_std = lr, retention_lr, s, prior_std
        self.gamma_steps = gamma_steps
        self.params = dict(model.named_parameters())
        self.initial = {name: p.detach().clone() for name, p in self.params.items()}
        first = next(iter(self.params.values()))
        self.generator = torch.Generator(device=first.device).manual_seed(seed)
        self.noise = first.new_empty(sum(p.numel() for p in self.params.values()))
        self.noise_chunks = self.noise.split([p.numel() for p in self.params.values()])
        self.lecun_std = None
        if lecun_scale is not None:
            if not math.isfinite(lecun_scale) or lecun_scale < 0:
                raise ValueError("lecun_scale must be finite and nonnegative")
            # One scale per element lets a single draw cover the entire MLP.
            self.lecun_std = torch.cat([
                first.new_full((p.numel(),), lecun_scale / math.sqrt(p.shape[1]))
                if p.ndim == 2 else first.new_zeros(p.numel())
                for p in self.params.values()
            ])
        self.retention = first.new_ones(len(self.params))  # gamma of the last step

    def start_task(self) -> None:
        """Nothing to do: Soft Reset is not told about the task boundaries."""

    def step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.model(x)
        self.retention = self.estimate_retention(x, y)
        self.update(x, y, self.retention)
        return logits

    def sample_prior_noise(self) -> None:
        """Fill the reusable buffer using the checkpointed generator."""
        if self.lecun_std is None:
            self.noise.normal_(std=self.prior_std, generator=self.generator)
            return
        # Inverse CDF of N(0,1) truncated at ±2, corrected as in models.lecun_init_.
        bound = math.erf(math.sqrt(2))
        self.noise.uniform_(-bound, bound, generator=self.generator)
        self.noise.erfinv_().mul_(math.sqrt(2) / 0.87962566103423978).mul_(self.lecun_std)

    def estimate_retention(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Take projected gradient steps from unit retention, with one prior draw per step."""
        gamma = self.noise.new_ones(len(self.params))
        for _ in range(self.gamma_steps):
            self.sample_prior_noise()
            gamma.requires_grad_(True)
            scale = (1 + gamma.square() * (self.s**2 - 1)).sqrt()
            sampled = {
                name: p.detach() + (1 - g) * (self.initial[name] - p.detach())
                + std * noise.view_as(p)
                for (name, p), g, std, noise in zip(
                    self.params.items(), gamma.unbind(), scale.unbind(), self.noise_chunks,
                    strict=True,
                )
            }
            loss = cross_entropy(functional_call(self.model, sampled, (x,)), y)
            (grad,) = torch.autograd.grad(loss, gamma)
            self.last_retention_grad = grad.detach()  # before projection, final inner step
            gamma = (gamma.detach() - self.retention_lr * grad).clamp_(0, 1)
        return gamma

    def reset(self, retention: torch.Tensor) -> torch.Tensor:
        """Move the parameters (Eq. 17) and return their learning rates (Eq. 18)."""
        with torch.no_grad():
            for (name, p), gamma in zip(self.params.items(), retention.unbind(), strict=True):
                p.lerp_(self.initial[name], 1 - gamma)
        squared = retention.square()
        return self.lr * (squared + (1 - squared) / self.s**2)

    def gradients(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Gradient of the loss at the current parameters."""
        return torch.autograd.grad(cross_entropy(self.model(x), y), tuple(self.params.values()))

    def update(self, x: torch.Tensor, y: torch.Tensor, retention: torch.Tensor) -> None:
        """Move the parameters first, then take an SGD step from the moved point (Eq. 19)."""
        rates = self.reset(retention)
        grads = self.gradients(x, y)
        with torch.no_grad():
            for p, grad, rate in zip(self.params.values(), grads, rates.unbind(), strict=True):
                p.sub_(rate * grad)


class SoftResetProximal(SoftReset):
    """Soft Reset with several updates of the parameters at each batch (Algorithm 3).

    After the move, it takes ``theta_steps`` gradient steps on the same batch, on the loss plus
    a penalty that keeps the parameters close to the moved point ``target`` (Eq. 41):
    ``prox_lambda / 2 * ||theta - target||^2 / r``, where ``r`` multiplies the learning rate.
    With one step, it is :class:`SoftReset`, since the penalty is zero at ``target``.

    Args:
        theta_steps: gradient steps on the parameters at each batch (K_theta).
        prox_lambda: strength of the penalty.
        **kwargs: arguments of :class:`SoftReset`.
    """

    def __init__(
        self, model: nn.Module, *, theta_steps: int, prox_lambda: float, **kwargs: Any
    ) -> None:
        super().__init__(model, **kwargs)
        if theta_steps < 1:
            raise ValueError("theta_steps must be positive")
        if not (math.isfinite(prox_lambda) and prox_lambda >= 0):
            raise ValueError("prox_lambda must be finite and nonnegative")
        self.theta_steps, self.prox_lambda = theta_steps, prox_lambda

    def update(self, x: torch.Tensor, y: torch.Tensor, retention: torch.Tensor) -> None:
        rates = self.reset(retention)
        targets = [p.detach().clone() for p in self.params.values()]
        for _ in range(self.theta_steps):
            grads = self.gradients(x, y)
            with torch.no_grad():
                for p, target, grad, rate in zip(
                    self.params.values(), targets, grads, rates.unbind(), strict=True
                ):
                    # The rate is lr * r, so r cancels out in the gradient of the penalty.
                    p.sub_(rate * grad + self.lr * self.prox_lambda * (p - target))


METHODS = ("sgd", "hard-reset", "l2-init", "soft-reset", "soft-reset-proximal")
# K_gamma of the paper: one step for "Soft Reset" in the figures, 10 for the proximal one (App. E)
GAMMA_STEPS = {"soft-reset": 1, "soft-reset-proximal": 10}


def build_method(
    name: str,
    config: str | Path | dict[str, Any],
    model: nn.Module,
    seed: int = 0,
    *,
    s: float = 0.6,
    retention_lr: float | None = None,
    p: float = 0.1,
    prior_sampler: str = "gaussian",
    gamma_steps: int | None = None,
    prox_lambda: float = 0.01,
    l2_lambda: float = 1e-3,
) -> OnlineSGD | HardReset | L2Init | SoftReset:
    """Build a method that trains ``model`` in place, with the ``optim`` section of a config.

    ``seed``, ``s``, ``retention_lr`` and ``p`` are used by the two Soft Resets. The prior standard
    deviation is ``p / sqrt(N)``, with ``N`` the width of the hidden layers (App. D.1, p = 0.1).
    With prior_sampler="lecun", use p times a fresh LeCun draw with zero biases.
    By default, ``retention_lr`` is the best value of the paper on random-label MNIST: 0.1 for
    Soft Reset (Fig. 10) and 1e-4 for the proximal one (Fig. 13), which takes 10 steps on
    ``gamma`` and 10 on the parameters (App. E).

    ``gamma_steps`` is K_gamma, the number of gradient steps on ``gamma`` at each batch, for the
    two Soft Resets. By default, 1 for Soft Reset and 10 for the proximal one (``GAMMA_STEPS``).

    ``prox_lambda`` is only used by Soft Reset Proximal. The paper selects it among 1, 0.1 and
    0.01 but does not give the best value: 0.01 is assumed.

    ``l2_lambda`` is only used by L2 Init. Its default is the best value of the paper on
    random-label MNIST (Fig. 11), the only benchmark for which it gives one.
    """
    if prior_sampler not in ("gaussian", "lecun"):
        raise ValueError(f"unknown prior sampler: {prior_sampler}")
    if prior_sampler == "lecun" and name not in ("soft-reset", "soft-reset-proximal"):
        raise ValueError("LeCun prior sampling requires a Soft Reset method")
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
    if retention_lr is None:
        retention_lr = 0.1 if name == "soft-reset" else 1e-4
    kwargs = {
        "lr": lr, "retention_lr": retention_lr, "s": s, "prior_std": prior_std, "seed": seed,
        "gamma_steps": GAMMA_STEPS[name] if gamma_steps is None else gamma_steps,
    }
    if prior_sampler == "lecun":
        kwargs["lecun_scale"] = p
    if name == "soft-reset":
        return SoftReset(model, **kwargs)
    return SoftResetProximal(model, theta_steps=10, prox_lambda=prox_lambda, **kwargs)
