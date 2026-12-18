from pathlib import Path
import numpy as np
import torch


def test_audit_paths(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from soft_audit import LONG, JOBS, S, ETA, SCREEN, settings, make_method, train_task, project
    from softresets.data.streams import RandomLabelStream
    assert len(JOBS) == 49 and len(SCREEN) == 93
    grid = {(c["p"], c["s"], c["eta"]) for c in LONG+SCREEN if c["variant"] == "standard"}
    assert grid == {(.05,s,e) for s in S for e in ETA} | {(p,s,.1) for p in (.01,.1) for s in S}
    task = RandomLabelStream(torch.rand(11,1,28,28), torch.arange(11)%10, 1, batch_size=8).task(0)
    for c in LONG:
        m = make_method(settings("uncropped"), c, 0, "cpu")
        d = train_task(m, task, c["variant"])
        assert d["gamma"].shape == (2,10)
        for i, size in enumerate([8,3]):
            expected = project(torch.tensor(d["grad"][i]), .1, c["variant"], size)
            np.testing.assert_allclose(d["gamma"][i], expected.numpy(), atol=1e-6)
    g = torch.tensor([2.,-1.,-2.,1.])
    torch.testing.assert_close(project(g,.1,"joint",8), torch.tensor([.9,.9,1.,1.]))
