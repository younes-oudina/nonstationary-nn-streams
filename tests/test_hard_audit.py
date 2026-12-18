from pathlib import Path
import numpy as np
import torch
from softresets.optim import HardReset
from softresets.data.streams import RandomLabelStream


def test_audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from audit_hard import measure, cases, summarize, config, prepare, batches
    grid = cases()
    from softresets.optim import build_method
    for case in grid:
        method = build_method("hard-reset", config(case), torch.nn.Linear(4, 2), 0)
        assert isinstance(method, HardReset)
    assert len(grid) == 30
    assert len({tuple(c.values()) for c in grid}) == 30
    assert config(grid[12])["stream"]["epochs_per_task"] == 400
    stream = RandomLabelStream(torch.rand(10, 1, 28, 28), torch.arange(10), 2,
                               batch_size=4, epochs_per_task=2, seed=0)
    task = prepare(stream.task(0), "center")
    m = HardReset(torch.nn.Linear(576, 10), lr=.1)
    x, y = next(task.batches())
    expected = (m.model(x).argmax(1) == y).float().mean().item()
    first = measure(m, task)
    second = measure(m, task)
    assert first["pre"][0] == expected
    np.testing.assert_array_equal(first["pre"], second["pre"])
    assert first["size"].tolist() == [4, 4, 2]*2
    repeated = list(batches(task, True))
    assert torch.equal(repeated[0][0], repeated[3][0])
    data = dict(pre=np.tile([0., 1.], 100), post=np.ones(200), size=np.tile([4, 1], 100))
    metrics = summarize(data, 100)["70"]
    assert metrics == dict(online=.5, weighted=.2, post=1., last=.5, cumulative_error=70.)
