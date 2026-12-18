from pathlib import Path
import torch


def test_crop_grid(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from crop20 import GRID, OPTIONS, settings, build_model, build_method, prepare, run_task
    from softresets.data.streams import RandomLabelStream
    assert len(set(GRID)) == len(GRID) == 36
    images = torch.rand(12, 1, 28, 28)
    labels = torch.arange(12) % 10
    for seed, name, crop in GRID[:12]:
        cfg = settings(crop)
        assert cfg["stream"]["num_tasks"] == 20 and cfg["stream"]["epochs_per_task"] == 70
        model = build_model(cfg, seed, "cpu")
        method = build_method(name, cfg, model, seed, **OPTIONS)
        s = cfg["stream"]
        stream = RandomLabelStream(images, labels, 2, batch_size=8, seed=seed,
                                   crop_size=s["crop_size"], crop_mode=s["crop_mode"])
        for task in stream:
            task = prepare(task, crop)
            assert task.crop_size is None
            if crop == "center":
                assert torch.equal(task.x, images[:, :, 2:26, 2:26])
            if crop == "uncropped":
                assert torch.equal(task.x, images)
            row = run_task(task, method, "soft" if name == "soft-reset" else name, "original")
            assert row["steps"] == 2 and row["examples"] == 12
            assert ("min_gamma" in row) == (name == "soft-reset")
