"""Sanity checks on the permuted patch MNIST stream (synthetic data, no download)."""

from pathlib import Path

import pytest
import torch

from softresets.config import load_config
from softresets.data import PermutedMNISTStream, PermutedPatchMNISTStream

PATCH_SIZES = [1, 2, 4, 7, 14]
KW = {"num_tasks": 5, "batch_size": 16, "seed": 0}


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(0)
    return torch.rand(100, 1, 28, 28, generator=g), torch.randint(0, 10, (100,), generator=g)


@pytest.mark.parametrize("p", PATCH_SIZES)
def test_each_slot_receives_the_right_intact_patch(data, p):
    x, y = data
    stream = PermutedPatchMNISTStream(x, y, patch_size=p, **KW)
    task, side = stream.task(2), 28 // p
    assert task.x.shape == x.shape and torch.equal(task.y, y)
    assert sorted(task.permutation.tolist()) == list(range(side**2))
    for slot, src in enumerate(task.permutation.tolist()):
        (r, c), (rs, cs) = divmod(slot, side), divmod(src, side)
        got = task.x[:, :, r * p : (r + 1) * p, c * p : (c + 1) * p]
        assert torch.equal(got, x[:, :, rs * p : (rs + 1) * p, cs * p : (cs + 1) * p])


def test_quadrant_example(data, monkeypatch):
    """[[A, B], [C, D]] -> [[D, A], [B, C]] for p = 14."""
    x, y = data
    stream = PermutedPatchMNISTStream(x, y, patch_size=14, **KW)
    monkeypatch.setattr(stream, "permutation", lambda k: torch.tensor([3, 0, 1, 2]))
    a, b, c, d = x[..., :14, :14], x[..., :14, 14:], x[..., 14:, :14], x[..., 14:, 14:]
    expected = torch.cat([torch.cat([d, a], dim=-1), torch.cat([b, c], dim=-1)], dim=-2)
    assert torch.equal(stream.task(0).x, expected)


def test_patch_size_1_is_permuted_mnist(data):
    x, y = data
    patch = PermutedPatchMNISTStream(x, y, patch_size=1, **KW)
    pixel = PermutedMNISTStream(x.flatten(1), y, **KW)
    for a, b in zip(patch, pixel, strict=True):
        assert torch.equal(a.x.flatten(1), b.x)
        for (xa, ya), (xb, yb) in zip(a.batches(), b.batches(), strict=True):
            assert torch.equal(xa.flatten(1), xb) and torch.equal(ya, yb)


def test_first_task_identity_option(data):
    stream = PermutedPatchMNISTStream(*data, patch_size=7, permute_first_task=False, **KW)
    assert torch.equal(stream.task(0).x, data[0])


def test_reproducible_from_seed(data):
    s1, s2 = (PermutedPatchMNISTStream(*data, patch_size=4, **KW) for _ in range(2))
    other = PermutedPatchMNISTStream(*data, patch_size=4, **(KW | {"seed": 1}))
    assert all(torch.equal(s1.permutation(k), s2.permutation(k)) for k in range(5))
    assert not torch.equal(s1.permutation(0), other.permutation(0))


def test_invalid_inputs(data):
    x, y = data
    for p in (0, 3, 5):
        with pytest.raises(ValueError):
            PermutedPatchMNISTStream(x, y, patch_size=p, **KW)
    with pytest.raises(ValueError):
        PermutedPatchMNISTStream(x.flatten(1), y, patch_size=2, **KW)


def test_from_config(data):
    cfg = load_config(Path(__file__).parents[1] / "configs" / "permuted_patch_mnist.yaml")
    assert cfg["stream"]["patch_sizes"] == PATCH_SIZES
    for p in PATCH_SIZES:
        stream = PermutedPatchMNISTStream.from_config(*data, cfg["stream"], seed=0, patch_size=p)
        assert stream.num_patches == (28 // p) ** 2
        assert stream.num_tasks == cfg["stream"]["num_tasks"]
