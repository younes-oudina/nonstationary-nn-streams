from collections import deque
from pathlib import Path
import copy
import torch
from softresets.optim import SoftReset
from softresets.data.streams import RandomLabelStream


def test_frequency(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from probe_frequency import variance_probe, step
    m = SoftReset(torch.nn.Linear(4, 2), lr=.1, retention_lr=.1, s=.6, prior_std=.1, seed=3)
    task = RandomLabelStream(torch.randn(19, 1, 2, 2), torch.zeros(19, dtype=torch.long),
                             num_tasks=1, batch_size=4, num_classes=2).task(0)
    ref = copy.deepcopy(m)
    result = variance_probe(m, task, 12, 4, 3)
    assert result["probe"].shape == (4, 3, 2)
    assert torch.equal(m.generator.get_state(), ref.generator.get_state())
    history = deque(maxlen=2)
    for i, (x, y) in enumerate(task.batches()):
        if i == 0:
            ref.step(x, y)
        _, gamma, grad, n = step(m, x, y, history, i, 2)
        assert n == [4, 0, 8, 0, 7][i]
        if i == 0:
            for a, b in zip(m.model.parameters(), ref.model.parameters()):
                torch.testing.assert_close(a, b)
        torch.testing.assert_close(gamma, (1 - .1 * grad).clamp(0, 1))
