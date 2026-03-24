from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_submission_frame, load_train_test, save_dataframe
from src.tabpfn_time import (
    TABPFN_TIME_DEFAULT_SEEDS,
    TABPFN_TIME_ROBUST_SEEDS,
    TabPFNTimeConfig,
    train_tabpfn_time_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TabPFN near-time pipeline.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-threshold-m", type=float, default=5000.0)
    parser.add_argument("--n-estimators", type=int, default=24)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TabPFNTimeConfig:
    seeds = list(TABPFN_TIME_ROBUST_SEEDS if args.robust else TABPFN_TIME_DEFAULT_SEEDS)
    n_estimators = args.n_estimators
    if args.smoke:
        n_estimators = min(n_estimators, 8)
    return TabPFNTimeConfig(
        fit_threshold_m=args.fit_threshold_m,
        n_estimators=n_estimators,
        seeds=seeds,
        device=args.device,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    payload = train_tabpfn_time_pipeline(
        data_dir=args.data_dir,
        config=config,
        output_dir=args.output_dir,
        verbose=True,
    )
    _, test_df = load_train_test(args.data_dir)
    submission = build_submission_frame(test_df["event_id"], payload["test_predictions"])
    save_dataframe(submission, args.output_dir / "submission.csv")
    print("Saved TabPFN outputs to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
