from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.zone_xgboost import ZONE_XGB_SEEDS_FAST, ZoneXGBoostConfig, train_zone_xgboost


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train zone-split XGBoost calibrators.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/zone_xgboost"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ZoneXGBoostConfig:
    config = ZoneXGBoostConfig(use_cuda=not args.cpu)
    if args.smoke:
        config.near_seeds = list(ZONE_XGB_SEEDS_FAST)
        config.far_seeds = list(ZONE_XGB_SEEDS_FAST)
        for config_map in [config.near_configs, config.far_configs]:
            for horizon in config_map:
                config_map[horizon]["n_estimators"] = min(config_map[horizon]["n_estimators"], 120)
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    train_zone_xgboost(
        data_dir=args.data_dir,
        config=config,
        output_dir=args.output_dir,
        verbose=True,
    )
    print("Saved XGBoost zone outputs to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
