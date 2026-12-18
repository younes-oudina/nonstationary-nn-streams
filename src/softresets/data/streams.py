"""Non-stationary task streams built on top of a fixed image set.

A stream is an iterable of :class:`Task`. Each task holds the transformed images and
labels, and yields mini-batches for online training. Everything is derived from a
single integer ``seed``: the permutation of task ``k`` and the order of its batches
depend only on ``(seed, k)``, so a task can be rebuilt on its own.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from softresets.data.transforms import random_crop_batch

# Streams of random numbers derived from (seed, task_id, purpose).
_PERMUTATION, _SHUFFLE, _LABELS, _CROP, _MASK, _FIXED_CROP = 0, 1, 2, 3, 4, 5


def _generator(seed: int, task_id: int, purpose: int) -> torch.Generator:
    state = np.random.SeedSequence([seed, task_id, purpose]).generate_state(1, dtype=np.uint64)
    return torch.Generator().manual_seed(int(state[0]))


def _batches_per_epoch(n: int, size: int, drop_last: bool) -> int:
    full, remainder = divmod(n, size)
    if drop_last and not full:
        raise ValueError("drop_last would leave no training batches")
    return full if drop_last else full + int(remainder != 0)


@dataclass
class Task:
    """One task of the stream: a fixed dataset seen for ``epochs`` epochs in batches.

    If ``crop_size`` is set, every batch is randomly cropped (one offset per image, redrawn
    each time the image is seen). If ``flatten``, batches are then reshaped to ``(B, D)``.
    """

    task_id: int
    x: torch.Tensor
    y: torch.Tensor
    batch_size: int
    epochs: int
    seed: int
    permutation: torch.Tensor | None = None
    crop_size: int | None = None
    flatten: bool = False
    drop_last: bool = False

    @property
    def num_steps(self) -> int:
        """Number of gradient steps (batches) in the task."""
        return self.epochs * _batches_per_epoch(len(self.x), self.batch_size, self.drop_last)

    def batches(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield ``(x, y)`` batches; data is reshuffled at each epoch."""
        g = _generator(self.seed, self.task_id, _SHUFFLE)
        g_crop = _generator(self.seed, self.task_id, _CROP)
        n = len(self.x)
        stop = n - n % self.batch_size if self.drop_last else n
        for _ in range(self.epochs):
            order = torch.randperm(n, generator=g).to(self.x.device)
            for start in range(0, stop, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = self.x[idx]
                if self.crop_size is not None:
                    xb = random_crop_batch(xb, self.crop_size, generator=g_crop)
                if self.flatten:
                    xb = xb.flatten(start_dim=1)
                yield xb, self.y[idx]

    def __len__(self) -> int:
        return self.num_steps


class PermutedMNISTStream:
    """Permuted MNIST: each task applies a fixed random pixel permutation to all images.

    Labels are unchanged across tasks; only the input distribution shifts.

    Args:
        x: flattened images, shape ``(N, D)``.
        y: labels, shape ``(N,)``.
        num_tasks: number of tasks in the stream.
        batch_size: size of the incoming batches.
        epochs_per_task: passes over the task data before switching to the next task.
        seed: seed of the stream (permutations and batch order).
        permute_first_task: if False, task 0 uses the original pixel order.
    """

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        num_tasks: int,
        batch_size: int = 16,
        epochs_per_task: int = 1,
        seed: int = 0,
        permute_first_task: bool = True,
    ) -> None:
        if x.ndim != 2:
            raise ValueError(f"x must be flattened to (N, D), got shape {tuple(x.shape)}")
        if len(x) != len(y):
            raise ValueError("x and y must have the same number of samples")
        self.x, self.y = x, y
        self.num_tasks = num_tasks
        self.batch_size = batch_size
        self.epochs_per_task = epochs_per_task
        self.seed = seed
        self.permute_first_task = permute_first_task

    @classmethod
    def from_config(
        cls, x: torch.Tensor, y: torch.Tensor, stream_cfg: dict, seed: int
    ) -> PermutedMNISTStream:
        """Build the stream from the ``stream`` section of a config."""
        return cls(
            x,
            y,
            num_tasks=stream_cfg["num_tasks"],
            batch_size=stream_cfg["batch_size"],
            epochs_per_task=stream_cfg["epochs_per_task"],
            seed=seed,
            permute_first_task=stream_cfg.get("permute_first_task", True),
        )

    @property
    def steps_per_task(self) -> int:
        return self.epochs_per_task * -(-len(self.x) // self.batch_size)

    def permutation(self, task_id: int) -> torch.Tensor:
        """Pixel permutation of task ``task_id`` (on CPU)."""
        d = self.x.shape[1]
        if task_id == 0 and not self.permute_first_task:
            return torch.arange(d)
        return torch.randperm(d, generator=_generator(self.seed, task_id, _PERMUTATION))

    def task(self, task_id: int) -> Task:
        if not 0 <= task_id < self.num_tasks:
            raise IndexError(f"task_id {task_id} out of range [0, {self.num_tasks})")
        perm = self.permutation(task_id)
        return Task(
            task_id=task_id,
            x=self.x[:, perm.to(self.x.device)],
            y=self.y,
            batch_size=self.batch_size,
            epochs=self.epochs_per_task,
            seed=self.seed,
            permutation=perm,
        )

    def __iter__(self) -> Iterator[Task]:
        for k in range(self.num_tasks):
            yield self.task(k)

    def __len__(self) -> int:
        return self.num_tasks


class PermutedPatchMNISTStream(PermutedMNISTStream):
    """Permuted patch MNIST: each task permutes the ``p x p`` patches of all images.

    The inside of each patch is left intact, so a larger ``p`` means a more stationary
    stream. ``patch_size=1`` gives exactly :class:`PermutedMNISTStream` for the same seed
    (up to the image shape).

    Permutations are drawn independently for each task. With few patches they can repeat:
    ``patch_size=14`` has only ``4! = 24`` of them, including the identity.

    Args:
        x: images, shape ``(N, 1, H, W)``.
        y: labels, shape ``(N,)``.
        patch_size: side ``p`` of the patches; must divide ``H`` and ``W``.
        **kwargs: see :class:`PermutedMNISTStream`.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, *, patch_size: int, **kwargs) -> None:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"x must have shape (N, 1, H, W), got {tuple(x.shape)}")
        h, w = x.shape[2:]
        if patch_size < 1 or h % patch_size or w % patch_size:
            raise ValueError(f"patch_size {patch_size} does not divide the image size {h}x{w}")
        super().__init__(x.flatten(start_dim=1), y, **kwargs)
        self.image_shape = (1, h, w)
        self.patch_size = patch_size

    @classmethod
    def from_config(
        cls, x: torch.Tensor, y: torch.Tensor, stream_cfg: dict, seed: int, *, patch_size: int
    ) -> PermutedPatchMNISTStream:
        """Build the stream from the ``stream`` section of a config, for one patch size."""
        return cls(
            x,
            y,
            patch_size=patch_size,
            num_tasks=stream_cfg["num_tasks"],
            batch_size=stream_cfg["batch_size"],
            epochs_per_task=stream_cfg["epochs_per_task"],
            seed=seed,
            permute_first_task=stream_cfg.get("permute_first_task", True),
        )

    @property
    def num_patches(self) -> int:
        _, h, w = self.image_shape
        return (h // self.patch_size) * (w // self.patch_size)

    def permutation(self, task_id: int) -> torch.Tensor:
        """Patch permutation of task ``task_id``: slot ``j`` receives patch ``perm[j]``."""
        if task_id == 0 and not self.permute_first_task:
            return torch.arange(self.num_patches)
        g = _generator(self.seed, task_id, _PERMUTATION)
        return torch.randperm(self.num_patches, generator=g)

    def pixel_permutation(self, task_id: int) -> torch.Tensor:
        """Patch permutation of task ``task_id`` written on the ``H * W`` pixels."""
        (_, h, w), p = self.image_shape, self.patch_size
        pixels = torch.arange(h * w).view(h // p, p, w // p, p)
        patches = pixels.permute(0, 2, 1, 3).reshape(self.num_patches, p, p)
        patches = patches[self.permutation(task_id)]
        return patches.view(h // p, w // p, p, p).permute(0, 2, 1, 3).reshape(-1)

    def task(self, task_id: int) -> Task:
        if not 0 <= task_id < self.num_tasks:
            raise IndexError(f"task_id {task_id} out of range [0, {self.num_tasks})")
        pixel_perm = self.pixel_permutation(task_id).to(self.x.device)
        return Task(
            task_id=task_id,
            x=self.x[:, pixel_perm].view(-1, *self.image_shape),
            y=self.y,
            batch_size=self.batch_size,
            epochs=self.epochs_per_task,
            seed=self.seed,
            permutation=self.permutation(task_id),
        )


class RandomLabelStream:
    """Random-label classification: each task draws new random labels for the same images.

    Labels are fixed within a task and redrawn at task boundaries. Images are randomly
    cropped first (one offset per image), then flattened for the MLP.

    With ``random_fraction < 1`` (partially random labels), each image independently gets a
    random label with this probability and keeps its true label otherwise. A random label
    can equal the true one by chance.

    Args:
        x: images, shape ``(N, C, H, W)``.
        y: true labels, shape ``(N,)``; not used by fully random uniform labels.
        num_tasks: number of tasks in the stream.
        batch_size: size of the incoming batches (the last batch of an epoch may be smaller).
        epochs_per_task: passes over the task data before switching to the next task.
        seed: seed of the stream (labels, batch order and crops).
        num_classes: number of classes.
        label_mode: ``"uniform"`` draws each label i.i.d. uniformly; ``"permute"`` shuffles
            the true labels across images (class counts are preserved).
        random_fraction: probability that an image gets a random label. Values below 1
            require ``label_mode="uniform"``.
        crop_size: side of the random crops, or None for no crop.
        crop_mode: ``"fixed"`` draws the crop of each image once, for the whole stream;
            ``"redraw"`` draws a new crop each time the image is seen.
        flatten: whether batches are flattened to ``(B, D)``.
        drop_last: omit the incomplete batch after each independent shuffle.
    """

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        num_tasks: int,
        batch_size: int = 128,
        epochs_per_task: int = 1,
        seed: int = 0,
        num_classes: int = 10,
        label_mode: str = "uniform",
        random_fraction: float = 1.0,
        crop_size: int | None = None,
        crop_mode: str = "fixed",
        flatten: bool = True,
        drop_last: bool = False,
    ) -> None:
        if x.ndim != 4:
            raise ValueError(f"x must have shape (N, C, H, W), got {tuple(x.shape)}")
        if len(x) != len(y):
            raise ValueError("x and y must have the same number of samples")
        if label_mode not in ("uniform", "permute"):
            raise ValueError(f"label_mode must be 'uniform' or 'permute', got {label_mode!r}")
        if not 0 <= random_fraction <= 1:
            raise ValueError(f"random_fraction must be in [0, 1], got {random_fraction}")
        if random_fraction < 1 and label_mode != "uniform":
            raise ValueError("random_fraction < 1 requires label_mode='uniform'")
        if crop_mode not in ("fixed", "redraw"):
            raise ValueError(f"crop_mode must be 'fixed' or 'redraw', got {crop_mode!r}")
        if crop_size is not None and not 1 <= crop_size <= min(x.shape[2:]):
            raise ValueError(f"crop_size {crop_size} is invalid for images {tuple(x.shape[2:])}")
        self.x, self.y = x, y
        self.num_tasks = num_tasks
        if drop_last and len(x) < batch_size:
            raise ValueError("drop_last would leave no training batches")
        self.drop_last = drop_last
        self.batch_size = batch_size
        self.epochs_per_task = epochs_per_task
        self.seed = seed
        self.num_classes = num_classes
        self.label_mode = label_mode
        self.random_fraction = random_fraction
        self.crop_size = crop_size
        self.crop_mode = crop_mode
        if crop_size is not None and crop_mode == "fixed":
            self.x = random_crop_batch(x, crop_size, _generator(seed, 0, _FIXED_CROP))
        self.flatten = flatten

    @classmethod
    def from_config(
        cls,
        x: torch.Tensor,
        y: torch.Tensor,
        stream_cfg: dict,
        seed: int,
        *,
        random_fraction: float = 1.0,
        epochs_per_task: int | None = None,
    ) -> RandomLabelStream:
        """Build the stream from the ``stream`` section of a config.

        ``random_fraction`` and ``epochs_per_task`` select one setting when the config lists
        several; by default labels are fully random and the epochs are read from the config.
        """
        if epochs_per_task is None:
            epochs_per_task = stream_cfg["epochs_per_task"]
        return cls(
            x,
            y,
            num_tasks=stream_cfg["num_tasks"],
            batch_size=stream_cfg["batch_size"],
            epochs_per_task=epochs_per_task,
            seed=seed,
            num_classes=stream_cfg["num_classes"],
            label_mode=stream_cfg["label_mode"],
            random_fraction=random_fraction,
            crop_size=stream_cfg["crop_size"],
            crop_mode=stream_cfg.get("crop_mode", "fixed"),
            flatten=stream_cfg["flatten"],
            drop_last=stream_cfg.get("drop_last", False),
        )

    @property
    def steps_per_task(self) -> int:
        batches = _batches_per_epoch(len(self.x), self.batch_size, self.drop_last)
        return self.epochs_per_task * batches

    def labels(self, task_id: int) -> torch.Tensor:
        """Labels of task ``task_id``, on the same device as ``y``."""
        g = _generator(self.seed, task_id, _LABELS)
        n = len(self.y)
        if self.label_mode == "permute":
            return self.y[torch.randperm(n, generator=g).to(self.y.device)]
        random = torch.randint(0, self.num_classes, (n,), generator=g).to(self.y.device)
        return torch.where(self.random_mask(task_id), random, self.y)

    def random_mask(self, task_id: int) -> torch.Tensor:
        """Boolean mask of the images that get a random label in task ``task_id``."""
        u = torch.rand(len(self.y), generator=_generator(self.seed, task_id, _MASK))
        return (u < self.random_fraction).to(self.y.device)

    def task(self, task_id: int) -> Task:
        if not 0 <= task_id < self.num_tasks:
            raise IndexError(f"task_id {task_id} out of range [0, {self.num_tasks})")
        return Task(
            task_id=task_id,
            x=self.x,
            y=self.labels(task_id),
            batch_size=self.batch_size,
            epochs=self.epochs_per_task,
            seed=self.seed,
            crop_size=self.crop_size if self.crop_mode == "redraw" else None,
            flatten=self.flatten,
            drop_last=self.drop_last,
        )

    def __iter__(self) -> Iterator[Task]:
        for k in range(self.num_tasks):
            yield self.task(k)

    def __len__(self) -> int:
        return self.num_tasks
