"""Sanity checks on the random-label stream and the random crop (synthetic data)."""

from pathlib import Path

import pytest
import torch

from softresets.config import load_config
from softresets.data import RandomLabelStream, random_crop_batch

KW = {"num_tasks": 4, "batch_size": 128, "epochs_per_task": 2, "crop_size": 24}


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(0)
    return torch.rand(300, 1, 28, 28, generator=g), torch.randint(0, 10, (300,), generator=g)


def offsets(crops, width, size):
    """Offsets of crops taken from images whose pixel (r, c) has value r * width + c."""
    ramp = torch.arange(width * width).view(width, width)
    top_left = crops[:, 0, 0, 0].long()
    for crop, t in zip(crops, top_left.tolist(), strict=True):
        i, j = divmod(t, width)
        for ch in range(crop.shape[0]):
            assert torch.equal(crop[ch].long(), ramp[i : i + size, j : j + size])
    return [divmod(t, width) for t in top_left.tolist()]


@pytest.mark.parametrize(("channels", "width", "size"), [(1, 28, 24), (3, 32, 28)])
def test_crop_is_contiguous_with_one_offset_per_image(channels, width, size):
    ramp = torch.arange(width * width).float().view(1, 1, width, width)
    x = ramp.expand(2000, channels, width, width)
    crops = random_crop_batch(x, size, generator=torch.Generator().manual_seed(0))
    assert crops.shape == (2000, channels, size, size)
    expected = {(i, j) for i in range(width - size + 1) for j in range(width - size + 1)}
    assert set(offsets(crops, width, size)) == expected  # all 25 offsets, not a single one


def test_crop_is_seeded_and_validated(data):
    x, _ = data
    a, b = (random_crop_batch(x, 24, torch.Generator().manual_seed(1)) for _ in range(2))
    assert torch.equal(a, b)
    assert torch.equal(random_crop_batch(x, 28), x)
    for size in (0, 29):
        with pytest.raises(ValueError):
            random_crop_batch(x, size)


def test_crops_are_redrawn_at_each_epoch():
    x = torch.arange(784.0).view(1, 1, 28, 28).expand(300, 1, 28, 28)
    stream = RandomLabelStream(
        x, torch.zeros(300).long(), flatten=False, crop_mode="redraw", **KW
    )
    task = stream.task(0)
    batches = [xb for xb, _ in task.batches()]
    epoch_0, epoch_1 = torch.cat(batches[:3]), torch.cat(batches[3:])
    assert offsets(epoch_0, 28, 24) != offsets(epoch_1, 28, 24)


def test_fixed_crop_is_the_default_and_is_the_same_for_all_tasks_and_epochs():
    """The batch order is recovered from the labels, unique to each image here."""
    n = 300
    x = torch.arange(784.0).view(1, 1, 28, 28).expand(n, 1, 28, 28)
    stream = RandomLabelStream(x, torch.arange(n), flatten=False, label_mode="permute", **KW)
    assert stream.crop_mode == "fixed"
    for k in (0, 3):
        task = stream.task(k)
        image_of_label = torch.argsort(task.y)  # the labels are a permutation of the images
        batches = list(task.batches())
        for epoch in (batches[:3], batches[3:]):
            for xb, yb in epoch:
                assert torch.equal(xb, stream.x[image_of_label[yb]])
    found = offsets(stream.x, 28, 24)
    assert len(set(found)) > 1  # one offset per image
    again = RandomLabelStream(x, torch.arange(n), seed=0, **KW)
    other = RandomLabelStream(x, torch.arange(n), seed=1, **KW)
    assert torch.equal(stream.x, again.x) and not torch.equal(stream.x, other.x)


@pytest.mark.parametrize("mode", ["uniform", "permute"])
def test_labels_change_across_tasks_and_are_reproducible(data, mode):
    s1, s2 = (RandomLabelStream(*data, label_mode=mode, **KW) for _ in range(2))
    other = RandomLabelStream(*data, label_mode=mode, seed=1, **KW)
    labels = [s1.labels(k) for k in range(4)]
    assert all(not torch.equal(labels[i], labels[j]) for i in range(4) for j in range(i))
    assert all(torch.equal(labels[k], s2.labels(k)) for k in range(4))
    assert not torch.equal(labels[0], other.labels(0))
    assert all(lab.dtype == torch.long and 0 <= lab.min() and lab.max() < 10 for lab in labels)
    if mode == "permute":
        counts = torch.bincount(data[1], minlength=10)
        assert all(torch.equal(torch.bincount(lab, minlength=10), counts) for lab in labels)


def test_labels_stay_attached_to_their_image():
    """Without crop, an image always comes with the label of the task, at every epoch."""
    n = 300
    x = torch.arange(float(n)).view(n, 1, 1, 1).expand(n, 1, 4, 4)
    task = RandomLabelStream(
        x, torch.zeros(n).long(), num_tasks=1, batch_size=128, epochs_per_task=2
    ).task(0)
    seen = []
    for xb, yb in task.batches():
        ids = xb[:, 0].long()
        assert torch.equal(yb, task.y[ids])
        seen += ids.tolist()
    assert sorted(seen) == sorted(list(range(n)) * 2)


def test_batches_shape_and_count(data):
    stream = RandomLabelStream(*data, **KW)
    task = stream.task(1)
    batches = list(task.batches())
    assert len(batches) == task.num_steps == stream.steps_per_task == 2 * 3
    assert [tuple(xb.shape) for xb, _ in batches[:3]] == [(128, 576), (128, 576), (44, 576)]
    again = list(task.batches())
    assert all(torch.equal(a[0], b[0]) for a, b in zip(batches, again, strict=True))


def test_invalid_inputs(data):
    x, y = data
    with pytest.raises(ValueError):
        RandomLabelStream(x.flatten(1), y, **KW)
    with pytest.raises(ValueError):
        RandomLabelStream(x, y, label_mode="other", **KW)
    with pytest.raises(ValueError):
        RandomLabelStream(x, y, crop_mode="other", **KW)
    with pytest.raises(ValueError):
        RandomLabelStream(x, y, **(KW | {"crop_size": 29}))


@pytest.mark.parametrize(
    ("name", "shape", "epochs", "crop"),
    [("random_label_mnist", (1, 28, 28), 400, 24), ("random_label_cifar10", (3, 32, 32), 70, 28)],
)
def test_from_config_matches_paper_setup(name, shape, epochs, crop):
    cfg = load_config(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    x, y = torch.rand(300, *shape), torch.zeros(300).long()
    stream = RandomLabelStream.from_config(x, y, cfg["stream"], seed=cfg["seeds"][0])
    assert (stream.batch_size, stream.epochs_per_task, stream.crop_size) == (128, epochs, crop)
    assert stream.crop_mode == "fixed"
    xb, _ = next(stream.task(0).batches())
    assert xb.shape == (128, shape[0] * crop * crop)


FRACTIONS = [0.2, 0.4, 0.6]


def partial(n=20_000, fraction=0.4, **kw):
    g = torch.Generator().manual_seed(0)
    x, y = torch.zeros(n, 1, 1, 1), torch.randint(0, 10, (n,), generator=g)
    return RandomLabelStream(x, y, num_tasks=3, random_fraction=fraction, **kw)


@pytest.mark.parametrize("fraction", FRACTIONS)
def test_partial_labels_fraction(fraction):
    stream = partial(fraction=fraction)
    mask, labels = stream.random_mask(1), stream.labels(1)
    assert mask.float().mean().item() == pytest.approx(fraction, abs=0.02)
    assert torch.equal(labels[~mask], stream.y[~mask])  # the others keep their true label
    # a random label equals the true one with probability 1 / 10
    changed = (labels != stream.y).float().mean().item()
    assert changed == pytest.approx(0.9 * fraction, abs=0.02)


def test_partial_labels_change_across_tasks_and_are_reproducible():
    s1, s2 = partial(), partial()
    assert not torch.equal(s1.random_mask(0), s1.random_mask(1))
    assert not torch.equal(s1.labels(0), s1.labels(1))
    assert all(torch.equal(s1.labels(k), s2.labels(k)) for k in range(3))
    assert torch.equal(s1.task(2).y, s1.labels(2))


def test_partial_labels_limits():
    assert torch.equal(partial(fraction=0.0).labels(0), partial(fraction=0.0).y)
    assert partial(fraction=1.0).random_mask(0).all()
    for kw in ({"fraction": 1.2}, {"fraction": -0.1}, {"fraction": 0.5, "label_mode": "permute"}):
        with pytest.raises(ValueError):
            partial(**kw)


def test_partial_from_config(data):
    cfg = load_config(Path(__file__).parents[1] / "configs" / "partial_random_label_mnist.yaml")
    sc = cfg["stream"]
    assert (sc["random_fractions"], sc["epochs_per_task"]) == (FRACTIONS, [30, 100, 400])
    for fraction in sc["random_fractions"]:
        for epochs in sc["epochs_per_task"]:
            stream = RandomLabelStream.from_config(
                *data, sc, seed=0, random_fraction=fraction, epochs_per_task=epochs
            )
            assert (stream.random_fraction, stream.epochs_per_task) == (fraction, epochs)
            assert (stream.num_tasks, stream.batch_size) == (200, 128)
    xb, _ = next(stream.task(0).batches())
    assert xb.shape == (128, 784)
