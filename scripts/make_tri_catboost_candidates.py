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
from src.stacked_survival import DEFAULT_TRI_NOTEBOOK_WEIGHTS, build_zone_stacked_predictions, search_stack_configuration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build tri-stack candidates with CatBoost calibrators.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--tri-component-dir", type=Path, required=True)
    parser.add_argument("--catboost-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/tri_catboost_candidates"))
    parser.add_argument("--tri-config", type=Path, default=None)
    return parser.parse_args()


def load_blend_config(path: Path | None, component_dir: Path) -> tuple[dict, float, str]:
    config_path = path if path is not None else component_dir / "config.json"
    if not config_path.exists():
        return DEFAULT_TRI_NOTEBOOK_WEIGHTS, 1.1, "constant1"
    with config_path.open("r", encoding="utf-8") as fp:
        config = json.load(fp)
    return (
        config.get("blend_weights", DEFAULT_TRI_NOTEBOOK_WEIGHTS),
        float(config.get("power_cal_24", 1.1)),
        config.get("p72_mode", "constant1"),
    )


def save_candidate(
    output_dir: Path,
    train_df,
    test_df,
    probabilities_train: np.ndarray,
    probabilities_test: np.ndarray,
    metadata: dict,
) -> None:
    ensure_directory(output_dir)
    submission = build_submission_frame(test_df["event_id"], probabilities_test)
    oof_frame = build_submission_frame(train_df["event_id"], probabilities_train)
    oof_frame.insert(1, "time_to_hit_hours", train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", train_df["event"])
    save_dataframe(submission, output_dir / "submission.csv")
    save_dataframe(oof_frame, output_dir / "oof_predictions.csv")
    save_json(metadata, output_dir / "config.json")


def main() -> None:
    args = parse_args()
    train_df, test_df = load_train_test(args.data_dir)
    tri_predictions = np.load(args.tri_component_dir / "predictions.npz")
    cat_predictions = np.load(args.catboost_dir / "predictions.npz")
    blend_weights, power24, p72_mode = load_blend_config(args.tri_config, args.tri_component_dir)

    variants = {
        "tri_cat_avg": {
            "oof_near": 0.5 * (tri_predictions["oof_lgb_near"] + cat_predictions["oof_near"]),
            "test_near": 0.5 * (tri_predictions["test_lgb_near"] + cat_predictions["test_near"]),
            "oof_far": 0.5 * (tri_predictions["oof_lgb_far"] + cat_predictions["oof_far"]),
            "test_far": 0.5 * (tri_predictions["test_lgb_far"] + cat_predictions["test_far"]),
        },
        "tri_cat_far_avg": {
            "oof_near": tri_predictions["oof_lgb_near"],
            "test_near": tri_predictions["test_lgb_near"],
            "oof_far": 0.5 * (tri_predictions["oof_lgb_far"] + cat_predictions["oof_far"]),
            "test_far": 0.5 * (tri_predictions["test_lgb_far"] + cat_predictions["test_far"]),
        },
        "tri_cat_only": {
            "oof_near": cat_predictions["oof_near"],
            "test_near": cat_predictions["test_near"],
            "oof_far": cat_predictions["oof_far"],
            "test_far": cat_predictions["test_far"],
        },
    }

    for variant_name, variant_payload in variants.items():
        tuned_weights, tuned_power, tuned_p72, tuned_metric, tuned_oof = search_stack_configuration(
            train_df=train_df,
            gbsa_predictions=tri_predictions["oof_gbsa"],
            cox_predictions=tri_predictions["oof_cox"],
            rsf_predictions=tri_predictions["oof_rsf"],
            lgb_near_predictions=variant_payload["oof_near"],
            lgb_far_predictions=variant_payload["oof_far"],
            blend_weights=blend_weights,
            power_cal_24=power24,
            p72_mode=p72_mode,
            lock_near_weights=True,
            search_far_weights=True,
            search_power_cal_24=True,
            search_p72_mode=True,
            verbose=True,
        )

        near_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < 5000.0
        tuned_test = build_zone_stacked_predictions(
            gbsa_predictions=tri_predictions["test_gbsa"],
            cox_predictions=tri_predictions["test_cox"],
            rsf_predictions=tri_predictions["test_rsf"],
            lgb_near_predictions=variant_payload["test_near"],
            lgb_far_predictions=variant_payload["test_far"],
            distance_values=test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
            near_mask=near_test,
            blend_weights=tuned_weights,
            power_cal_24=tuned_power,
            p72_mode=tuned_p72,
        )

        metric = compute_metric_report(
            time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
            event_values=train_df["event"].to_numpy(dtype=int),
            prediction_matrix=tuned_oof,
        ).to_dict()
        save_candidate(
            output_dir=args.output_root / variant_name,
            train_df=train_df,
            test_df=test_df,
            probabilities_train=tuned_oof,
            probabilities_test=tuned_test,
            metadata={
                "variant": variant_name,
                "metric_report": metric,
                "blend_weights": tuned_weights,
                "power_cal_24": tuned_power,
                "p72_mode": tuned_p72,
            },
        )

    print("Saved tri + CatBoost candidates to", args.output_root.resolve())


if __name__ == "__main__":
    main()
