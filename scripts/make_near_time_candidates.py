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
from src.postprocess import enforce_monotonicity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build near-time blend candidates.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--near-time-dir", type=Path, required=True)
    parser.add_argument("--tri-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/near_time_candidates"))
    return parser.parse_args()


def save_candidate(
    output_dir: Path,
    train_df,
    test_df,
    train_predictions: np.ndarray,
    test_predictions: np.ndarray,
    metadata: dict,
) -> None:
    ensure_directory(output_dir)
    submission = build_submission_frame(test_df["event_id"], test_predictions)
    oof_frame = build_submission_frame(train_df["event_id"], train_predictions)
    oof_frame.insert(1, "time_to_hit_hours", train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", train_df["event"])
    save_dataframe(submission, output_dir / "submission.csv")
    save_dataframe(oof_frame, output_dir / "oof_predictions.csv")
    save_json(metadata, output_dir / "config.json")


def main() -> None:
    args = parse_args()
    train_df, test_df = load_train_test(args.data_dir)
    near_predictions = np.load(args.near_time_dir / "predictions.npz")

    variants: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {
        "near_time_only": (
            near_predictions["oof_predictions"],
            near_predictions["test_predictions"],
            {"source": "near_time"},
        ),
    }

    if args.tri_dir is not None:
        tri_predictions = np.load(args.tri_dir / "predictions.npz")
        tri_oof = tri_predictions["oof_predictions"]
        tri_test = tri_predictions["test_predictions"]
        best_weight = 0.5
        best_metric = None
        best_oof = None
        for weight in np.linspace(0.2, 0.8, 13):
            blend_oof = enforce_monotonicity(
                weight * near_predictions["oof_predictions"] + (1.0 - weight) * tri_oof
            )
            metric = compute_metric_report(
                time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
                event_values=train_df["event"].to_numpy(dtype=int),
                prediction_matrix=blend_oof,
            )
            if best_metric is None or metric.hybrid_score > best_metric.hybrid_score:
                best_metric = metric
                best_weight = float(weight)
                best_oof = blend_oof

        blend_test = enforce_monotonicity(
            best_weight * near_predictions["test_predictions"] + (1.0 - best_weight) * tri_test
        )
        variants["near_time_tri_blend"] = (
            best_oof,
            blend_test,
            {
                "source": "near_time + tri_stack",
                "near_time_weight": best_weight,
                "metric_report": best_metric.to_dict(),
            },
        )
        near_override_oof = tri_oof.copy()
        near_override_test = tri_test.copy()
        near_mask_train = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < 5000.0
        near_mask_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < 5000.0
        near_override_oof[near_mask_train] = near_predictions["oof_predictions"][near_mask_train]
        near_override_test[near_mask_test] = near_predictions["test_predictions"][near_mask_test]
        near_override_oof = enforce_monotonicity(near_override_oof)
        near_override_test = enforce_monotonicity(near_override_test)
        variants["near_time_near_override"] = (
            near_override_oof,
            near_override_test,
            {"source": "near override on tri_stack"},
        )

    for variant_name, (train_predictions, test_predictions, metadata) in variants.items():
        metric = compute_metric_report(
            time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
            event_values=train_df["event"].to_numpy(dtype=int),
            prediction_matrix=train_predictions,
        ).to_dict()
        payload = dict(metadata)
        payload["metric_report"] = metric
        save_candidate(
            output_dir=args.output_root / variant_name,
            train_df=train_df,
            test_df=test_df,
            train_predictions=train_predictions,
            test_predictions=test_predictions,
            metadata=payload,
        )

    print("Saved near-time candidates to", args.output_root.resolve())


if __name__ == "__main__":
    main()
