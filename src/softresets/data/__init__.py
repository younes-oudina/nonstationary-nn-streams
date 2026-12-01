"""Datasets and non-stationary task streams."""

from softresets.data.build import build_stream, list_settings
from softresets.data.datasets import load_image_dataset
from softresets.data.streams import (
    PermutedMNISTStream,
    PermutedPatchMNISTStream,
    RandomLabelStream,
    Task,
)
from softresets.data.transforms import random_crop_batch

__all__ = [
    "PermutedMNISTStream",
    "PermutedPatchMNISTStream",
    "RandomLabelStream",
    "Task",
    "build_stream",
    "list_settings",
    "load_image_dataset",
    "random_crop_batch",
]
