"""Batch transforms applied to the incoming data."""

from __future__ import annotations

import torch


def random_crop_batch(
    x: torch.Tensor, size: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Crop ``(B, C, H, W)`` to ``(B, C, size, size)`` with one random offset per image.

    ``torchvision.transforms.RandomCrop`` applied to a batch would use the same offset for
    all its images. Offsets are drawn on CPU, so that a seeded (CPU) ``generator`` gives the
    same crops on every device.
    """
    b, c, h, w = x.shape
    if not 1 <= size <= min(h, w):
        raise ValueError(f"crop size {size} is invalid for images of size {h}x{w}")
    i = torch.randint(0, h - size + 1, (b,), generator=generator).to(x.device)
    j = torch.randint(0, w - size + 1, (b,), generator=generator).to(x.device)
    span = torch.arange(size, device=x.device)
    rows = (i[:, None] + span)[:, None, :, None]  # (B, 1, size, 1)
    cols = (j[:, None] + span)[:, None, None, :]  # (B, 1, 1, size)
    batch = torch.arange(b, device=x.device)[:, None, None, None]
    channels = torch.arange(c, device=x.device)[None, :, None, None]
    return x[batch, channels, rows, cols]
