from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hazard import HazardConfig, run_hazard_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the GPU discrete hazard model.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hazard"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> HazardConfig:
    config = HazardConfig(device=args.device)
    if args.smoke:
        config.hidden_dims = (64, 32)
        config.max_epochs = 80
        config.patience = 15
        config.seeds = config.seeds[:2]
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    artifacts = run_hazard_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        config=config,
        verbose=True,
    )
    print("Hazard metric:", artifacts.metric_report)
    print("Device used:", artifacts.device_used)
    print("Saved hazard artifacts to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
