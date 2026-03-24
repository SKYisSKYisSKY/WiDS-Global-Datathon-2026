from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_submission_frame, ensure_directory, load_train_test, save_dataframe, save_json
from src.metrics import compute_metric_report
from src.stacked_survival import (
    DEFAULT_TRI_NOTEBOOK_WEIGHTS,
    build_zone_stacked_predictions,
    search_stack_configuration,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Postprocess tri-stack component predictions.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--component-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tune-far", action="store_true")
    parser.add_argument("--tune-p72", action="store_true")
    parser.add_argument("--tune-power24", action="store_true")
    parser.add_argument("--unlock-near", action="store_true")
    parser.add_argument("--p72-mode", type=str, default=None)
    parser.add_argument("--power24", type=float, default=None)
    return parser.parse_args()


def load_config(component_dir: Path) -> tuple[dict, dict]:
    config_path = component_dir / "config.json"
    if not config_path.exists():
        return {}, DEFAULT_TRI_NOTEBOOK_WEIGHTS
    with config_path.open("r", encoding="utf-8") as fp:
        config = json.load(fp)
    return config, config.get("blend_weights", DEFAULT_TRI_NOTEBOOK_WEIGHTS)


def main() -> None:
    args = parse_args()
    train_df, test_df = load_train_test(args.data_dir)
    predictions = np.load(args.component_dir / "predictions.npz")
    raw_config, initial_weights = load_config(args.component_dir)

    initial_power = (
        float(args.power24)
        if args.power24 is not None
        else float(raw_config.get("power_cal_24", 1.1))
    )
    initial_p72 = args.p72_mode or raw_config.get("p72_mode", "constant1")

    weights, power24, p72_mode, metric_report, oof_predictions = search_stack_configuration(
        train_df=train_df,
        gbsa_predictions=predictions["oof_gbsa"],
        cox_predictions=predictions["oof_cox"],
        rsf_predictions=predictions["oof_rsf"],
        lgb_near_predictions=predictions["oof_lgb_near"],
        lgb_far_predictions=predictions["oof_lgb_far"],
        blend_weights=initial_weights,
        power_cal_24=initial_power,
        p72_mode=initial_p72,
        lock_near_weights=not args.unlock_near,
        search_far_weights=args.tune_far,
        search_power_cal_24=args.tune_power24,
        search_p72_mode=args.tune_p72,
        verbose=True,
    )

    near_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < 5000.0
    test_predictions = build_zone_stacked_predictions(
        gbsa_predictions=predictions["test_gbsa"],
        cox_predictions=predictions["test_cox"],
        rsf_predictions=predictions["test_rsf"],
        lgb_near_predictions=predictions["test_lgb_near"],
        lgb_far_predictions=predictions["test_lgb_far"],
        distance_values=test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        near_mask=near_test,
        blend_weights=weights,
        power_cal_24=power24,
        p72_mode=p72_mode,
    )

    output_dir = ensure_directory(args.output_dir)
    submission = build_submission_frame(test_df["event_id"], test_predictions)
    oof_frame = build_submission_frame(train_df["event_id"], oof_predictions)
    oof_frame.insert(1, "time_to_hit_hours", train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", train_df["event"])

    save_dataframe(submission, output_dir / "submission.csv")
    save_dataframe(oof_frame, output_dir / "oof_predictions.csv")
    save_json(
        {
            "metric_report": metric_report,
            "blend_weights": weights,
            "power_cal_24": power24,
            "p72_mode": p72_mode,
            "source_component_dir": str(args.component_dir.resolve()),
        },
        output_dir / "config.json",
    )
    np.savez_compressed(
        output_dir / "predictions.npz",
        oof_predictions=oof_predictions,
        test_predictions=test_predictions,
    )

    refreshed_metric = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=oof_predictions,
    ).to_dict()
    print("Postprocessed tri-stack metric:", refreshed_metric)
    print("Saved postprocessed tri-stack to", output_dir.resolve())


if __name__ == "__main__":
    main()
