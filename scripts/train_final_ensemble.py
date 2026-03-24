from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.blend import optimize_two_model_blend
from src.data import build_submission_frame, ensure_directory, load_train_test, save_dataframe, save_json
from src.metrics import compute_metric_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend baseline and hazard predictions.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--hazard-dir", type=Path, default=Path("outputs/hazard"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/final_ensemble"))
    parser.add_argument("--no-group-overrides", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, test_df = load_train_test(args.data_dir)

    baseline_predictions = np.load(args.baseline_dir / "predictions.npz")
    hazard_predictions = np.load(args.hazard_dir / "predictions.npz")

    baseline_oof = baseline_predictions["oof_final"]
    baseline_test = baseline_predictions["test_final"]
    hazard_oof = hazard_predictions["oof_predictions"]
    hazard_test = hazard_predictions["test_predictions"]

    blend_result = optimize_two_model_blend(
        train_df=train_df,
        test_df=test_df,
        primary_oof=baseline_oof,
        secondary_oof=hazard_oof,
        primary_test=baseline_test,
        secondary_test=hazard_test,
        allow_group_overrides=not args.no_group_overrides,
        verbose=True,
    )

    output_dir = ensure_directory(args.output_dir)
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
    print("Final ensemble metric:", metric_report)
    print("Saved final ensemble artifacts to", output_dir.resolve())


if __name__ == "__main__":
    main()
