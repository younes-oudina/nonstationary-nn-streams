"""Download the images of a config and check that its task streams can be built.

Only the raw images are stored in data/. The tasks (permutations, random labels, crops)
are generated on the fly from the seed, so nothing else has to be saved or shared.

Usage:
    python scripts/prepare_data.py --config configs/permuted_mnist.yaml
    python scripts/prepare_data.py --config configs/random_label_mnist.yaml --seed 1
    python scripts/prepare_data.py --all                 # every config of configs/
    python scripts/prepare_data.py --all --root /content/data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from softresets.config import load_config
from softresets.data import build_stream, list_settings

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def prepare(config: Path, seed: int | None, root: Path | None) -> None:
    cfg = load_config(config)
    used_seed = cfg["seeds"][0] if seed is None else seed
    print(f"[{cfg['name']}] {cfg['data']['dataset']}, seed {used_seed}")
    for settings in list_settings(cfg):
        stream = build_stream(cfg, seed=used_seed, root=root, **settings)
        x, y = next(stream.task(0).batches())
        label = ", ".join(f"{k}={v}" for k, v in settings.items())
        print(
            f"  {label + ': ' if label else ''}{len(stream)} tasks x {stream.steps_per_task:,} steps, "
            f"batch x {tuple(x.shape)} y {tuple(y.shape)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, help="path of a YAML config")
    group.add_argument("--all", action="store_true", help="prepare every config of configs/")
    parser.add_argument("--seed", type=int, help="seed of the streams (default: first of the config)")
    parser.add_argument("--root", type=Path, help="directory of the images (default: data/)")
    args = parser.parse_args()

    if args.config is not None and not args.config.is_file():
        parser.error(f"config not found: {args.config}")
    configs = sorted(CONFIG_DIR.glob("*.yaml")) if args.all else [args.config]
    for config in configs:
        prepare(config, args.seed, args.root)
    print("Done.")


if __name__ == "__main__":
    main()
