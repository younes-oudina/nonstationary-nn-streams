"""Sanity checks on the networks built from the configs."""

from pathlib import Path

import pytest
import torch

from softresets.config import load_config
from softresets.models import CNN, MLP, build_model, input_shape

CONFIGS = Path(__file__).parents[1] / "configs"
EXPECTED = {
    "permuted_mnist": (MLP, (784,)),
    "permuted_patch_mnist": (CNN, (1, 28, 28)),
    "random_label_mnist": (MLP, (576,)),
    "random_label_cifar10": (MLP, (2352,)),
    "partial_random_label_mnist": (MLP, (784,)),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_every_config_gives_its_network(name):
    cls, shape = EXPECTED[name]
    path = CONFIGS / f"{name}.yaml"
    model = build_model(path)
    assert isinstance(model, cls) and input_shape(path) == shape
    logits = model(torch.rand(16, *shape))
    assert logits.shape == (16, 10)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_architectures_of_the_paper():
    mlp = build_model(CONFIGS / "random_label_mnist.yaml")
    assert [layer.out_features for layer in mlp.hidden] == [256] * 4
    cnn = build_model(CONFIGS / "permuted_patch_mnist.yaml")
    assert len(cnn.convs) == 4
    assert sum(isinstance(m, torch.nn.Linear) for m in cnn.modules()) == 2


def test_seed_controls_the_initialisation_only():
    path = CONFIGS / "permuted_mnist.yaml"
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    a, b, c = (build_model(path, seed=s) for s in (0, 0, 1))
    assert torch.equal(torch.rand(3), expected)  # the global random state is unchanged
    wa, wb, wc = (next(m.parameters()) for m in (a, b, c))
    assert torch.equal(wa, wb) and not torch.equal(wa, wc)


def test_changes_of_the_config_are_followed():
    cfg = load_config(CONFIGS / "random_label_cifar10.yaml")
    cfg["stream"]["crop_size"] = None
    cfg["model"]["hidden_sizes"] = [32]
    model = build_model(cfg)
    assert model(torch.rand(2, 3 * 32 * 32)).shape == (2, 10) and len(model.hidden) == 1


@pytest.mark.parametrize("name", ["random_label_mnist", "permuted_patch_mnist"])
def test_lecun_init(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    default = build_model(cfg, seed=0)
    cfg["model"]["init"] = "lecun"
    model, same, other = (build_model(cfg, seed=s) for s in (0, 0, 1))
    layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear | torch.nn.Conv2d)]
    assert len(layers) == (5 if name == "random_label_mnist" else 6)
    for layer in layers:
        fan_in = layer.weight[0].numel()
        assert torch.isclose(layer.weight.std() * fan_in**0.5, torch.tensor(1.0), atol=0.15)
        assert layer.weight.abs().max() * fan_in**0.5 <= 2.28  # truncated
        assert not layer.bias.any()
    first = [next(m.parameters()) for m in (model, same, other, default)]
    assert torch.equal(first[0], first[1])
    assert not torch.equal(first[0], first[2]) and not torch.equal(first[0], first[3])


def test_errors():
    for name, section, key, value in [
        ("permuted_mnist", "model", "type", "nope"),
        ("permuted_mnist", "model", "activation", "tanh"),
        ("permuted_mnist", "model", "init", "nope"),
        ("permuted_mnist", "data", "flatten", False),  # MLP on images
        ("permuted_patch_mnist", "data", "flatten", True),  # CNN on vectors
        ("permuted_patch_mnist", "model", "pool_after", [5]),
        ("permuted_patch_mnist", "model", "kernel_size", 2),
    ]:
        cfg = load_config(CONFIGS / f"{name}.yaml")
        cfg[section][key] = value
        with pytest.raises(ValueError):
            build_model(cfg)
