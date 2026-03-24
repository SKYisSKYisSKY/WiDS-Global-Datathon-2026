from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_submission_frame, load_train_test, save_dataframe
from src.near_time import NEAR_TIME_SEEDS_FAST, NearTimeConfig, train_near_time_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train near-time two-stage wildfire model.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/near_time"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gate-threshold-m", type=float, default=5000.0)
    parser.add_argument("--gate-softness-m", type=float, default=0.0)
    parser.add_argument("--fit-threshold-m", type=float, default=5000.0)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> NearTimeConfig:
    config = NearTimeConfig(
        fit_threshold_m=args.fit_threshold_m,
        gate_threshold_m=args.gate_threshold_m,
        gate_softness_m=args.gate_softness_m,
    )
    if args.smoke:
        config.seeds = list(NEAR_TIME_SEEDS_FAST)
        for horizon in config.horizon_configs:
            config.horizon_configs[horizon]["n_estimators"] = min(
                config.horizon_configs[horizon]["n_estimators"],
                140,
            )
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    payload = train_near_time_pipeline(
        data_dir=args.data_dir,
        config=config,
        output_dir=args.output_dir,
        verbose=True,
    )
    _, test_df = load_train_test(args.data_dir)
    submission = build_submission_frame(test_df["event_id"], payload["test_predictions"])
    save_dataframe(submission, args.output_dir / "submission.csv")
    print("Saved near-time outputs to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
