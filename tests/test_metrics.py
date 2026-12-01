"""Sanity checks on the online metrics."""

import pytest
import torch

from softresets.metrics import OnlineAccuracy, batch_accuracy


def logits_for(predictions):
    return torch.nn.functional.one_hot(torch.tensor(predictions), 10).float()


def test_batch_accuracy():
    assert batch_accuracy(logits_for([1, 2, 3, 4]), torch.tensor([1, 2, 0, 0])).item() == 0.5


def test_per_task_and_average():
    metric = OnlineAccuracy()
    # task 0: steps of accuracy 1 (4 images) and 0 (1 image) -> A_0 = 0.5, not 0.8
    metric.update(logits_for([1, 2, 3, 4]), torch.tensor([1, 2, 3, 4]))
    metric.update(logits_for([1]), torch.tensor([2]))
    assert metric.end_task() == pytest.approx(0.5)
    # task 1 has another number of steps: A_T averages the tasks, not the steps
    metric.update(logits_for([1]), torch.tensor([1]))
    assert metric.end_task() == pytest.approx(1.0)
    assert metric.per_task == pytest.approx([0.5, 1.0])
    assert metric.average() == pytest.approx(0.75)
    # errors of the three steps: 0 + 1 + 0
    assert metric.cumulative_error() == pytest.approx(1.0)


def test_unfinished_task_is_not_in_the_average():
    metric = OnlineAccuracy()
    metric.update(logits_for([1]), torch.tensor([1]))
    metric.end_task()
    metric.update(logits_for([1]), torch.tensor([2]))
    assert metric.average() == 1.0
    assert metric.cumulative_error() == 0.0


def test_no_gradient_is_kept():
    metric = OnlineAccuracy()
    metric.update(torch.rand(4, 10, requires_grad=True), torch.zeros(4).long())
    assert not metric._total.requires_grad


def test_errors_without_data():
    with pytest.raises(RuntimeError):
        OnlineAccuracy().end_task()
    with pytest.raises(RuntimeError):
        OnlineAccuracy().average()
    with pytest.raises(RuntimeError):
        OnlineAccuracy().cumulative_error()
