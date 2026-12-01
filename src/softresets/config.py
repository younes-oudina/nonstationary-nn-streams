"""Loading of the YAML experiment configs stored in configs/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and return it as a nested dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    """Interpret a relative path from the current directory, then from the repository."""
    path = Path(path).expanduser()
    return path if path.is_absolute() or path.exists() else REPO_ROOT / path


def read_config(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Return a config given as a path (see :func:`resolve_path`) or already loaded."""
    if isinstance(config, dict):
        return config
    path = resolve_path(config)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {config}")
    return load_config(path)
