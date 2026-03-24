from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stacked_survival import (
    STACK_COX_SEEDS_FAST,
    STACK_FAR_LGB_SEEDS_FULL,
    STACK_GBSA_SEEDS_FAST,
    STACK_LGB_SEEDS_FAST,
    STACK_NEAR_LGB_SEEDS_FULL,
    STACK_RSF_SEEDS_FAST,
    StackedSurvivalConfig,
    run_stacked_survival_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the tri-survival distance-stratified stack.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tri_stack_public"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reduced-seeds", action="store_true")
    parser.add_argument("--tune-far", action="store_true")
    parser.add_argument("--tune-p72", action="store_true")
    parser.add_argument("--tune-power24", action="store_true")
    parser.add_argument("--unlock-near", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> StackedSurvivalConfig:
    config = StackedSurvivalConfig()
    if args.reduced_seeds:
        config.gbsa_seeds = config.gbsa_seeds[:20]
        config.cox_seeds = config.cox_seeds[:10]
        config.rsf_seeds = config.rsf_seeds[:10]
        config.near_lgb_seeds = config.near_lgb_seeds[:20]
        config.far_lgb_seeds = config.far_lgb_seeds[:20]

    if args.smoke:
        config.gbsa_configs = config.gbsa_configs[:2]
        config.gbsa_seeds = list(STACK_GBSA_SEEDS_FAST[:3])
        config.cox_alphas = config.cox_alphas[:3]
        config.cox_seeds = list(STACK_COX_SEEDS_FAST)
        config.rsf_configs = config.rsf_configs[:2]
        config.rsf_seeds = list(STACK_RSF_SEEDS_FAST)
        config.near_lgb_seeds = list(STACK_LGB_SEEDS_FAST[:5])
        config.far_lgb_seeds = list(STACK_LGB_SEEDS_FAST[:5])

    config.search_far_weights = args.tune_far
    config.search_p72_mode = args.tune_p72
    config.search_power_cal_24 = args.tune_power24
    config.lock_near_weights = not args.unlock_near
    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)
    artifacts = run_stacked_survival_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        config=config,
        verbose=True,
    )
    print("Tri-stack metric:", artifacts.metric_report)
    print("Saved tri-stack artifacts to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
