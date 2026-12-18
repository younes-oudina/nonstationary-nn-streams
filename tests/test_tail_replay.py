"""Paired replay must leave exactly one normal update and consume one draw."""

import torch

from softresets.optim import SoftReset


def test_replay_is_noninvasive(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from replay_tail import replay

    def new():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            return SoftReset(
                torch.nn.Linear(3, 2), lr=0.1, retention_lr=0.1, s=0.6, prior_std=0.03, seed=3
            )

    a, b = new(), new()
    rng = torch.Generator().manual_seed(7)
    short = torch.rand(2, 3, generator=rng), torch.tensor([1, 0])
    full = torch.rand(8, 3, generator=rng), torch.arange(8) % 2
    for _ in range(3):
        records = replay(a, short, full, 8)
        b.step(*short)
        assert a.lr == b.lr
        assert torch.equal(a.generator.get_state(), b.generator.get_state())
        assert set(records) == {"skip", "sgd", "scaled", "ordinary"}
        for x, y in zip(a.model.parameters(), b.model.parameters(), strict=True):
            assert torch.equal(x, y)
        assert torch.equal(a.step(*full), b.step(*full))
        assert torch.equal(a.retention, b.retention)
        assert records["ordinary"]["reset"] == (1 - b.retention).tolist()
