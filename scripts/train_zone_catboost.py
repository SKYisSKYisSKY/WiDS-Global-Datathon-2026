from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.zone_catboost import (
    ZONE_CATBOOST_SEEDS_FAST,
    ZoneCatBoostConfig,
    train_zone_catboost,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train zone-split CatBoost calibrators.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/zone_catboost"))
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ZoneCatBoostConfig:
    config = ZoneCatBoostConfig()
    if args.smoke:
        config.near_seeds = list(ZONE_CATBOOST_SEEDS_FAST)
        config.far_seeds = list(ZONE_CATBOOST_SEEDS_FAST)
        for config_map in [config.near_configs, config.far_configs]:
            for horizon in config_map:
                config_map[horizon]["iterations"] = min(config_map[horizon]["iterations"], 120)
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    train_zone_catboost(
        data_dir=args.data_dir,
        config=config,
        output_dir=args.output_dir,
        verbose=True,
    )
    print("Saved CatBoost zone outputs to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
