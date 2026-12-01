"""Build a task stream from a config, without handling the images by hand."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import torch

from softresets.config import read_config, resolve_path
from softresets.data.datasets import load_image_dataset
from softresets.data.streams import (
    PermutedMNISTStream,
    PermutedPatchMNISTStream,
    RandomLabelStream,
)

_STREAMS = {
    "permuted": PermutedMNISTStream,
    "permuted_patch": PermutedPatchMNISTStream,
    "random_label": RandomLabelStream,
}
# Settings of a stream: argument of build_stream -> key of the config listing its values.
_SETTINGS = {
    "patch_size": "patch_sizes",
    "random_fraction": "random_fractions",
    "epochs_per_task": "epochs_per_task",
}

Stream = PermutedMNISTStream | RandomLabelStream


def _setting_values(stream_cfg: dict[str, Any]) -> dict[str, list]:
    return {
        arg: stream_cfg[key]
        for arg, key in _SETTINGS.items()
        if isinstance(stream_cfg.get(key), list)
    }


def list_settings(config: str | Path | dict[str, Any]) -> list[dict[str, Any]]:
    """All the settings of a config, as keyword arguments of :func:`build_stream`.

    Returns ``[{}]`` if the config describes a single stream.
    """
    values = _setting_values(read_config(config)["stream"])
    return [dict(zip(values, combo, strict=True)) for combo in product(*values.values())]


def build_stream(
    config: str | Path | dict[str, Any],
    seed: int | None = None,
    *,
    root: str | Path | None = None,
    device: str | torch.device = "cpu",
    download: bool = True,
    **settings: Any,
) -> Stream:
    """Load the images of a config (downloaded if needed) and build its stream.

    Args:
        config: path of a YAML config (relative to the current directory or to the
            repository), or an already loaded config.
        seed: seed of the stream; by default the first one of ``seeds`` in the config.
        root: directory of the raw images; by default ``data.root`` in the config.
        device: where to put the images.
        download: whether to download missing images.
        **settings: one value for each setting listed by the config: ``patch_size`` for
            permuted patch MNIST, ``random_fraction`` and ``epochs_per_task`` for partially
            random-label MNIST. See :func:`list_settings`.
    """
    cfg = read_config(config)
    data_cfg, stream_cfg = cfg["data"], cfg["stream"]
    kind = stream_cfg["type"]
    if kind not in _STREAMS:
        raise ValueError(f"unknown stream type {kind!r}, expected one of {sorted(_STREAMS)}")

    allowed = _setting_values(stream_cfg)
    if set(settings) != set(allowed):
        raise ValueError(
            f"{cfg['name']} expects the settings {sorted(allowed)}, got {sorted(settings)}; "
            f"possible values: {allowed}"
        )
    for arg, value in settings.items():
        if value not in allowed[arg]:
            raise ValueError(f"{arg}={value!r} is not in the config, expected one of {allowed[arg]}")

    x, y = load_image_dataset(
        data_cfg["dataset"],
        root=Path(root) if root is not None else resolve_path(data_cfg["root"]),
        split=data_cfg["split"],
        num_images=data_cfg["num_images"],
        subset_seed=data_cfg["subset_seed"],
        normalize=data_cfg["normalize"],
        flatten=data_cfg["flatten"],
        device=device,
        download=download,
    )
    seed = cfg["seeds"][0] if seed is None else seed
    return _STREAMS[kind].from_config(x, y, stream_cfg, seed, **settings)
