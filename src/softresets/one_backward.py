"""One-backward adaptive reset, with separate coefficients for weights and biases."""
import math

import torch
from torch.nn.functional import cross_entropy


class OneBackwardReset:
    def __init__(self, model, *, lr, eta):
        if not (math.isfinite(lr) and lr > 0 and math.isfinite(eta) and eta >= 0):
            raise ValueError("Expected finite lr > 0 and eta >= 0")
        self.model, self.lr, self.eta = model, lr, eta
        self.params = dict(model.named_parameters())
        self.initial = {k: p.detach().clone() for k, p in self.params.items()}

    def start_task(self):
        """Keep the original anchor across all tasks."""

    def step(self, x, y):
        logits = self.model(x)
        grads = torch.autograd.grad(cross_entropy(logits, y), tuple(self.params.values()))
        with torch.no_grad():
            strengths = []
            for (name, p), g in zip(self.params.items(), grads, strict=True):
                delta = p - self.initial[name]
                strength = (self.eta * (g * delta).sum()).clamp(0, 1)
                # Both terms use the same pre-update weights and gradient.
                p.add_(g, alpha=-self.lr).addcmul_(delta, strength, value=-1)
                strengths.append(strength)
            self.strengths = torch.stack(strengths)
        return logits.detach()
