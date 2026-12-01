"""Sanity checks on build_stream, with synthetic images in place of the downloads."""

from pathlib import Path

import pytest
import torch

from softresets.config import REPO_ROOT, load_config
from softresets.data import build, build_stream, list_settings

CONFIGS = Path(__file__).parents[1] / "configs"
# config -> (number of settings, shape of an image in a batch)
EXPECTED = {
    "permuted_mnist": (1, (784,)),
    "permuted_patch_mnist": (5, (1, 28, 28)),
    "random_label_mnist": (1, (576,)),
    "random_label_cifar10": (1, (2352,)),
    "partial_random_label_mnist": (9, (784,)),
}


@pytest.fixture(autouse=True)
def fake_images(monkeypatch):
    def load(name, *, num_images, flatten, device, root, **kw):
        g = torch.Generator().manual_seed(0)
        shape = (1, 28, 28) if name == "mnist" else (3, 32, 32)
        x = torch.rand(300, *shape, generator=g)
        load.root = root
        return (x.flatten(1) if flatten else x), torch.randint(0, 10, (300,), generator=g)

    monkeypatch.setattr(build, "load_image_dataset", load)
    return load


def test_every_config_is_covered():
    assert {p.stem for p in CONFIGS.glob("*.yaml")} == set(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_every_config_builds(name):
    path = CONFIGS / f"{name}.yaml"
    n_settings, shape = EXPECTED[name]
    settings = list_settings(path)
    assert len(settings) == n_settings
    cfg = load_config(path)
    for s in settings:
        stream = build_stream(path, **s)
        assert len(stream) == cfg["stream"]["num_tasks"]
        xb, yb = next(stream.task(0).batches())
        assert xb.shape == (cfg["stream"]["batch_size"], *shape) and len(yb) == len(xb)


def test_seed_and_paths(monkeypatch, tmp_path, fake_images):
    monkeypatch.chdir(tmp_path)  # configs and data are found from any directory
    default = build_stream("configs/permuted_mnist.yaml")
    assert fake_images.root == REPO_ROOT / "data"
    assert default.seed == 0
    a, b = (build_stream("configs/permuted_mnist.yaml", seed=1) for _ in range(2))
    assert torch.equal(a.task(3).x, b.task(3).x)
    assert not torch.equal(a.task(3).x, default.task(3).x)
    build_stream("configs/permuted_mnist.yaml", root=tmp_path)
    assert fake_images.root == tmp_path


def test_settings_reach_the_stream():
    stream = build_stream(
        CONFIGS / "partial_random_label_mnist.yaml", random_fraction=0.4, epochs_per_task=100
    )
    assert (stream.random_fraction, stream.epochs_per_task) == (0.4, 100)
    assert build_stream(CONFIGS / "permuted_patch_mnist.yaml", patch_size=7).patch_size == 7


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("permuted_patch_mnist", {}),
        ("permuted_patch_mnist", {"patch_size": 3}),
        ("permuted_mnist", {"patch_size": 4}),
        ("partial_random_label_mnist", {"random_fraction": 0.4}),
    ],
)
def test_wrong_settings(name, settings):
    with pytest.raises(ValueError):
        build_stream(CONFIGS / f"{name}.yaml", **settings)


def test_unknown_config_or_type():
    with pytest.raises(FileNotFoundError):
        build_stream("configs/nope.yaml")
    cfg = load_config(CONFIGS / "permuted_mnist.yaml")
    cfg["stream"]["type"] = "nope"
    with pytest.raises(ValueError):
        build_stream(cfg)
