from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import BaselineArtifacts, BaselineConfig, run_public_baseline, save_baseline_artifacts
from src.blend import optimize_two_model_blend, search_baseline_postprocess
from src.data import build_submission_frame, ensure_directory, save_dataframe, save_json
from src.hazard import HazardConfig, run_hazard_pipeline
from src.metrics import compute_metric_report
from src.postprocess import blend_baseline_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full WiDS training pipeline.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-hazard", action="store_true")
    parser.add_argument("--no-group-overrides", action="store_true")
    return parser.parse_args()


def maybe_optimize_baseline(artifacts: BaselineArtifacts) -> BaselineArtifacts:
    search_result = search_baseline_postprocess(
        train_df=artifacts.train_df,
        gbsa_oof=artifacts.oof_gbsa,
        lgb_oof_matrix=artifacts.oof_lgb_matrix,
        initial_config=artifacts.config.blend_config,
        verbose=True,
    )
    updated_config = replace(artifacts.config, blend_config=search_result.blend_config)
    updated_oof = blend_baseline_predictions(
        gbsa_predictions=artifacts.oof_gbsa,
        lgb_prediction_matrix=artifacts.oof_lgb_matrix,
        distance_values=artifacts.train_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=search_result.blend_config,
    )
    updated_test = blend_baseline_predictions(
        gbsa_predictions=artifacts.test_gbsa,
        lgb_prediction_matrix=artifacts.test_lgb_matrix,
        distance_values=artifacts.test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=search_result.blend_config,
    )
    updated_metric = compute_metric_report(
        time_values=artifacts.train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=artifacts.train_df["event"].to_numpy(dtype=int),
        prediction_matrix=updated_oof,
    ).to_dict()
    return replace(
        artifacts,
        config=updated_config,
        oof_final=updated_oof,
        test_final=updated_test,
        metric_report=updated_metric,
    )


def build_baseline_config(use_engineered_surv: bool, smoke: bool) -> BaselineConfig:
    config = BaselineConfig(use_engineered_surv_features=use_engineered_surv)
    if smoke:
        config.gbsa_configs = config.gbsa_configs[:2]
        config.gbsa_seeds = config.gbsa_seeds[:2]
        config.lgb_seeds = config.lgb_seeds[:5]
    return config


def build_hazard_config(device: str, smoke: bool) -> HazardConfig:
    config = HazardConfig(device=device)
    if smoke:
        config.hidden_dims = (64, 32)
        config.max_epochs = 80
        config.patience = 15
        config.seeds = config.seeds[:2]
    return config


def save_final_ensemble(
    train_df,
    test_df,
    blend_result,
    output_dir: Path,
) -> None:
    output_dir = ensure_directory(output_dir)
    submission = build_submission_frame(test_df["event_id"], blend_result.test_predictions)
    oof_frame = build_submission_frame(train_df["event_id"], blend_result.oof_predictions)
    oof_frame.insert(1, "time_to_hit_hours", train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", train_df["event"])

    metric_report = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=blend_result.oof_predictions,
    ).to_dict()

    save_dataframe(submission, output_dir / "submission.csv")
    save_dataframe(oof_frame, output_dir / "oof_predictions.csv")
    save_json(
        {
            "global_weight": blend_result.global_weight,
            "group_weights": blend_result.group_weights,
            "metric_report": metric_report,
        },
        output_dir / "blend_config.json",
    )
    np.savez_compressed(
        output_dir / "predictions.npz",
        oof_predictions=blend_result.oof_predictions,
        test_predictions=blend_result.test_predictions,
    )


def main() -> None:
    args = parse_args()
    output_root = ensure_directory(args.output_root)

    public_baseline = maybe_optimize_baseline(
        run_public_baseline(
            data_dir=args.data_dir,
            output_dir=None,
            config=build_baseline_config(use_engineered_surv=False, smoke=args.smoke),
            verbose=True,
        )
    )
    save_baseline_artifacts(public_baseline, output_root / "baseline_public")

    engineered_baseline = maybe_optimize_baseline(
        run_public_baseline(
            data_dir=args.data_dir,
            output_dir=None,
            config=build_baseline_config(use_engineered_surv=True, smoke=args.smoke),
            verbose=True,
        )
    )
    save_baseline_artifacts(engineered_baseline, output_root / "baseline_engineered")

    best_baseline = (
        engineered_baseline
        if engineered_baseline.metric_report["hybrid_score"] >= public_baseline.metric_report["hybrid_score"]
        else public_baseline
    )
    save_baseline_artifacts(best_baseline, output_root / "baseline_best")

    summary = {
        "baseline_public": public_baseline.metric_report,
        "baseline_engineered": engineered_baseline.metric_report,
        "baseline_best": best_baseline.metric_report,
    }

    if args.skip_hazard:
        save_json(summary, output_root / "pipeline_summary.json")
        print("Skipped hazard training.")
        print(summary)
        return

    hazard_artifacts = run_hazard_pipeline(
        data_dir=args.data_dir,
        output_dir=output_root / "hazard",
        config=build_hazard_config(device=args.device, smoke=args.smoke),
        verbose=True,
    )
    summary["hazard"] = hazard_artifacts.metric_report

    blend_result = optimize_two_model_blend(
        train_df=best_baseline.train_df,
        test_df=best_baseline.test_df,
        primary_oof=best_baseline.oof_final,
        secondary_oof=hazard_artifacts.oof_predictions,
        primary_test=best_baseline.test_final,
        secondary_test=hazard_artifacts.test_predictions,
        allow_group_overrides=not args.no_group_overrides,
        verbose=True,
    )
    save_final_ensemble(
        train_df=best_baseline.train_df,
        test_df=best_baseline.test_df,
        blend_result=blend_result,
        output_dir=output_root / "final_ensemble",
    )
    summary["final_ensemble"] = compute_metric_report(
        time_values=best_baseline.train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=best_baseline.train_df["event"].to_numpy(dtype=int),
        prediction_matrix=blend_result.oof_predictions,
    ).to_dict()
    save_json(summary, output_root / "pipeline_summary.json")

    print("Pipeline summary:", summary)


if __name__ == "__main__":
    main()
