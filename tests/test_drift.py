from pathlib import Path
import torch
from softresets.optim import SoftReset
from softresets.data.streams import RandomLabelStream


def test_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from probe_drift import schedule
    stream = RandomLabelStream(torch.randn(40, 1, 2, 2), torch.zeros(40, dtype=torch.long),
                               num_tasks=10, epochs_per_task=1, batch_size=8, seed=3)
    for i, (a, b) in enumerate(zip(schedule(stream, "stationary"), schedule(stream, "single"))):
        assert torch.equal(a.y, stream.labels(0))
        assert torch.equal(b.y, stream.labels(int(i >= 5)))
        assert torch.equal(next(a.batches())[0], next(b.batches())[0])


def test_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from probe_drift import estimate
    m = SoftReset(torch.nn.Linear(4, 2), lr=.1, retention_lr=.1, s=.6, prior_std=.1, seed=3)
    x, y = torch.randn(8, 4), torch.arange(8) % 2
    for policy in ("soft", "mc4", "frozen"):
        g, gamma = estimate(m, x, y, policy)
        assert g.shape == (4 if policy == "mc4" else 1, 2)
        expected = (1 - .1*g.mean(0)).clamp(0, 1)
        torch.testing.assert_close(gamma, torch.ones_like(gamma) if policy == "frozen" else expected)
