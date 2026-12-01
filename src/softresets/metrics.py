"""Online metrics of the plasticity benchmarks (Galashov et al. 2024, Sec. 5)."""

from __future__ import annotations

import torch


def batch_accuracy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Accuracy ``a_i^t`` on one batch, as a scalar tensor (no GPU synchronisation)."""
    return (logits.argmax(dim=1) == y).float().mean()


class OnlineAccuracy:
    """Online accuracy per task and over all tasks, and cumulative error.

    - per task (Eq. 25): ``A_t = 1/N sum_i a_i^t``, with ``a_i^t`` the accuracy on the batch of
      step ``i`` and ``N`` the number of steps of the task;
    - over all tasks (Fig. 5): ``A_T = 1/T sum_t A_t``;
    - cumulative error: sum of ``1 - a_i^t`` over all the steps of all the tasks. The paper
      selects the hyperparameters with the smallest one (App. D.1).

    Every step has the same weight, even if its batch is smaller. Call :meth:`update` with
    the predictions made *before* the model is trained on the batch, then :meth:`end_task`
    at the end of each task.
    """

    def __init__(self) -> None:
        self.per_task: list[float] = []
        self._cumulative_error = 0.0
        self._total: torch.Tensor | float = 0.0
        self._steps = 0

    def update(self, logits: torch.Tensor, y: torch.Tensor) -> None:
        """Add the batch of one step to the current task."""
        self._total = self._total + batch_accuracy(logits.detach(), y)
        self._steps += 1

    def end_task(self) -> float:
        """Close the current task and return its ``A_t``."""
        if self._steps == 0:
            raise RuntimeError("end_task() called without any update() in the task")
        total = float(self._total)
        self.per_task.append(total / self._steps)
        self._cumulative_error += self._steps - total
        self._total, self._steps = 0.0, 0
        return self.per_task[-1]

    def average(self) -> float:
        """``A_T``, over the tasks closed so far."""
        if not self.per_task:
            raise RuntimeError("no task has been closed with end_task()")
        return sum(self.per_task) / len(self.per_task)

    def cumulative_error(self) -> float:
        """Sum of ``1 - a_i^t`` over the steps of the tasks closed so far."""
        if not self.per_task:
            raise RuntimeError("no task has been closed with end_task()")
        return self._cumulative_error
