from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import BaselineArtifacts, BaselineConfig, run_public_baseline, save_baseline_artifacts
from src.blend import search_baseline_postprocess
from src.metrics import compute_metric_report
from src.postprocess import blend_baseline_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the public GBSA + IPCW-LGB baseline.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--use-engineered-surv", action="store_true")
    parser.add_argument("--optimize-postprocess", action="store_true")
    parser.add_argument(
        "--lgb-seed-mode",
        choices=["all45", "first20", "range42_61"],
        default="all45",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BaselineConfig:
    config = BaselineConfig(use_engineered_surv_features=args.use_engineered_surv)
    if args.lgb_seed_mode == "first20":
        config.lgb_seeds = config.lgb_seeds[:20]
    elif args.lgb_seed_mode == "range42_61":
        config.lgb_seeds = list(range(42, 62))
    if args.smoke:
        config.gbsa_configs = config.gbsa_configs[:2]
        config.gbsa_seeds = config.gbsa_seeds[:2]
        config.lgb_seeds = config.lgb_seeds[:5]
    return config


def apply_optimized_postprocess(artifacts: BaselineArtifacts) -> BaselineArtifacts:
    search_result = search_baseline_postprocess(
        train_df=artifacts.train_df,
        gbsa_oof=artifacts.oof_gbsa,
        lgb_oof_matrix=artifacts.oof_lgb_matrix,
        initial_config=artifacts.config.blend_config,
        verbose=True,
    )
    optimized_config = replace(artifacts.config, blend_config=search_result.blend_config)
    optimized_oof = blend_baseline_predictions(
        gbsa_predictions=artifacts.oof_gbsa,
        lgb_prediction_matrix=artifacts.oof_lgb_matrix,
        distance_values=artifacts.train_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=search_result.blend_config,
    )
    optimized_test = blend_baseline_predictions(
        gbsa_predictions=artifacts.test_gbsa,
        lgb_prediction_matrix=artifacts.test_lgb_matrix,
        distance_values=artifacts.test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=search_result.blend_config,
    )
    optimized_metric = compute_metric_report(
        time_values=artifacts.train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=artifacts.train_df["event"].to_numpy(dtype=int),
        prediction_matrix=optimized_oof,
    ).to_dict()
    return replace(
        artifacts,
        config=optimized_config,
        oof_final=optimized_oof,
        test_final=optimized_test,
        metric_report=optimized_metric,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    artifacts = run_public_baseline(
        data_dir=args.data_dir,
        output_dir=None,
        config=config,
        verbose=True,
    )

    if args.optimize_postprocess:
        artifacts = apply_optimized_postprocess(artifacts)

    save_baseline_artifacts(artifacts, args.output_dir)
    print("Baseline metric:", artifacts.metric_report)
    print("Saved baseline artifacts to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
