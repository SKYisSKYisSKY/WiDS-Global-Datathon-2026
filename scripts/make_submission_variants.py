from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import ensure_directory, load_train_test, save_dataframe
from src.postprocess import enforce_monotonicity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create heuristic submission variants.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tri", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/submission_variants"))
    return parser.parse_args()


def load_submission(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = ["event_id", "prob_12h", "prob_24h", "prob_48h", "prob_72h"]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected submission schema in {path}")
    return frame


def save_submission(output_dir: Path, frame: pd.DataFrame) -> None:
    ensure_directory(output_dir)
    save_dataframe(frame, output_dir / "submission.csv")


def main() -> None:
    args = parse_args()
    _, test_df = load_train_test(args.data_dir)
    baseline = load_submission(args.baseline)
    tri = load_submission(args.tri)

    if not baseline["event_id"].equals(tri["event_id"]):
        raise ValueError("Submission event_id order mismatch.")

    output_root = ensure_directory(args.output_root)
    baseline_probs = baseline[["prob_12h", "prob_24h", "prob_48h", "prob_72h"]].to_numpy(dtype=float)
    tri_probs = tri[["prob_12h", "prob_24h", "prob_48h", "prob_72h"]].to_numpy(dtype=float)
    distance_values = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float)
    near_mask = distance_values < 5000.0

    variants: dict[str, np.ndarray] = {}

    variants["tri_tuned_copy"] = tri_probs.copy()
    variants["tri_blend_baseline_85_15"] = enforce_monotonicity(0.85 * tri_probs + 0.15 * baseline_probs)
    variants["tri_blend_baseline_70_30"] = enforce_monotonicity(0.70 * tri_probs + 0.30 * baseline_probs)

    tri_near_baseline_far = tri_probs.copy()
    tri_near_baseline_far[~near_mask] = baseline_probs[~near_mask]
    variants["tri_near_baseline_far"] = enforce_monotonicity(tri_near_baseline_far)

    tri_core_baseline_edges = tri_probs.copy()
    tri_core_baseline_edges[:, 0] = baseline_probs[:, 0]
    tri_core_baseline_edges[:, 3] = np.maximum(baseline_probs[:, 3], tri_core_baseline_edges[:, 2])
    variants["tri_core_baseline_edges"] = enforce_monotonicity(tri_core_baseline_edges)

    tri_baseline72 = tri_probs.copy()
    tri_baseline72[:, 3] = np.maximum(baseline_probs[:, 3], tri_baseline72[:, 2])
    variants["tri_with_baseline72"] = enforce_monotonicity(tri_baseline72)

    for variant_name, probabilities in variants.items():
        frame = pd.DataFrame(
            {
                "event_id": baseline["event_id"],
                "prob_12h": probabilities[:, 0],
                "prob_24h": probabilities[:, 1],
                "prob_48h": probabilities[:, 2],
                "prob_72h": probabilities[:, 3],
            }
        )
        save_submission(output_root / variant_name, frame)

    print("Saved variants to", output_root.resolve())
    print("Variants:", ", ".join(variants.keys()))


if __name__ == "__main__":
    main()
