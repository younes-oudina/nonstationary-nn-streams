"""Networks of the benchmarks, built from the ``model`` section of a config.

No batch or layer normalization is used (Galashov et al. 2024, App. D.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch
from torch import nn

from softresets.config import read_config

_IMAGE_SHAPES = {"mnist": (1, 28, 28), "cifar10": (3, 32, 32)}
INITS = ("pytorch_default", "lecun")


class MLP(nn.Module):
    """Fully-connected ReLU network on flattened inputs ``(B, D)``."""

    def __init__(self, in_features: int, hidden_sizes: Sequence[int], num_classes: int = 10) -> None:
        super().__init__()
        sizes = [in_features, *hidden_sizes]
        self.hidden = nn.ModuleList(
            nn.Linear(a, b) for a, b in pairwise(sizes)
        )
        self.output = nn.Linear(sizes[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.hidden:
            x = torch.relu(layer(x))
        return self.output(x)


class CNN(nn.Module):
    """Convolutional ReLU network with two fully-connected layers, on ``(B, C, H, W)``.

    Args:
        in_shape: shape ``(C, H, W)`` of an image.
        channels: output channels of each convolution (padded, stride 1).
        kernel_size: side of the kernels (odd, so that the padding keeps the size).
        pool_after: convolutions (numbered from 1) followed by a 2x2 max-pooling.
        fc_size: width of the first fully-connected layer; the second one is the output.
    """

    def __init__(
        self,
        in_shape: tuple[int, int, int],
        channels: Sequence[int],
        kernel_size: int = 3,
        pool_after: Sequence[int] = (),
        fc_size: int = 256,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        c, h, w = in_shape
        sizes = [c, *channels]
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, kernel_size, padding=kernel_size // 2)
            for a, b in pairwise(sizes)
        )
        self.pool_after = set(pool_after)
        if not self.pool_after <= set(range(1, len(channels) + 1)):
            raise ValueError(f"pool_after must contain layers from 1 to {len(channels)}")
        n = 2 ** len(self.pool_after)
        self.fc = nn.Linear(sizes[-1] * (h // n) * (w // n), fc_size)
        self.output = nn.Linear(fc_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs, 1):
            x = torch.relu(conv(x))
            if i in self.pool_after:
                x = torch.max_pool2d(x, 2)
        x = torch.relu(self.fc(x.flatten(start_dim=1)))
        return self.output(x)


def lecun_init_(model: nn.Module) -> None:
    """LeCun initialisation, in place: weights of variance ``1 / fan_in``, zero biases.

    Same as ``lecun_normal`` in JAX: the normal distribution is truncated at two standard
    deviations, and 0.8796 (its standard deviation after truncation) corrects the variance.
    The default of PyTorch has a variance 3 times smaller for the weights, and random biases.

    On random-label CIFAR-10, SGD with a learning rate of 0.1 often diverges from it.
    """
    for layer in model.modules():
        if isinstance(layer, nn.Linear | nn.Conv2d):
            fan_in = layer.weight[0].numel()
            std = fan_in**-0.5 / 0.87962566103423978
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(layer.bias)


def input_shape(config: str | Path | dict[str, Any]) -> tuple[int, ...]:
    """Shape of one input of the stream of a config, without the batch dimension."""
    cfg = read_config(config)
    c, h, w = _IMAGE_SHAPES[cfg["data"]["dataset"]]
    stream_cfg = cfg["stream"]
    crop = stream_cfg.get("crop_size")
    if crop is not None:
        h = w = crop
    flat = cfg["data"]["flatten"] or stream_cfg.get("flatten", False)
    return (c * h * w,) if flat else (c, h, w)


def build_model(
    config: str | Path | dict[str, Any],
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Build the network of a config, with the input size of its stream.

    Args:
        config: path of a YAML config (relative to the current directory or to the
            repository), or an already loaded config.
        seed: seed of the initialisation; by default the first one of ``seeds``. The global
            random state is left unchanged.
        device: where to put the network.
    """
    cfg = read_config(config)
    model_cfg = cfg["model"]
    if model_cfg.get("activation", "relu") != "relu":
        raise ValueError(f"model.activation must be 'relu', got {model_cfg['activation']!r}")
    init = model_cfg.get("init", "pytorch_default")
    if init not in INITS:
        raise ValueError(f"unknown model.init {init!r}, expected one of {INITS}")
    shape = input_shape(cfg)
    num_classes = cfg["stream"].get("num_classes", 10)
    seed = cfg["seeds"][0] if seed is None else seed

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if model_cfg["type"] == "mlp":
            if len(shape) != 1:
                raise ValueError(f"an MLP needs flattened inputs, the stream gives {shape}")
            model = MLP(shape[0], model_cfg["hidden_sizes"], num_classes)
        elif model_cfg["type"] == "cnn":
            if len(shape) != 3:
                raise ValueError(f"a CNN needs (C, H, W) inputs, the stream gives {shape}")
            model = CNN(
                shape,
                model_cfg["channels"],
                kernel_size=model_cfg["kernel_size"],
                pool_after=model_cfg["pool_after"],
                fc_size=model_cfg["fc_size"],
                num_classes=num_classes,
            )
        else:
            raise ValueError(f"unknown model type {model_cfg['type']!r}, expected 'mlp' or 'cnn'")
        if init == "lecun":
            lecun_init_(model)
    return model.to(device)
