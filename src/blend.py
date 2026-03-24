from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.metrics import compute_metric_report
from src.postprocess import BlendConfig, blend_baseline_predictions, blend_two_model_predictions, enforce_monotonicity


@dataclass
class BaselineSearchResult:
    blend_config: BlendConfig
    metric_report: dict[str, float]


@dataclass
class TwoModelBlendResult:
    global_weight: float
    group_weights: dict[str, float] = field(default_factory=dict)
    metric_report: dict[str, float] = field(default_factory=dict)
    oof_predictions: np.ndarray | None = None
    test_predictions: np.ndarray | None = None


def evaluate_baseline_config(
    train_df: pd.DataFrame,
    gbsa_oof: np.ndarray,
    lgb_oof_matrix: np.ndarray,
    blend_config: BlendConfig,
) -> dict[str, float]:
    blended_oof = blend_baseline_predictions(
        gbsa_predictions=gbsa_oof,
        lgb_prediction_matrix=lgb_oof_matrix,
        distance_values=train_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=blend_config,
    )
    return compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=blended_oof,
    ).to_dict()


def search_baseline_postprocess(
    train_df: pd.DataFrame,
    gbsa_oof: np.ndarray,
    lgb_oof_matrix: np.ndarray,
    initial_config: BlendConfig | None = None,
    verbose: bool = True,
) -> BaselineSearchResult:
    best_config = initial_config or BlendConfig()
    best_metric = evaluate_baseline_config(
        train_df=train_df,
        gbsa_oof=gbsa_oof,
        lgb_oof_matrix=lgb_oof_matrix,
        blend_config=best_config,
    )

    blend_candidates = np.round(np.arange(0.60, 1.01, 0.05), 2)
    alpha_candidates = [0.9, 1.0, 1.05, 1.1, 1.15, 1.2]

    for w24 in blend_candidates:
        for w48 in blend_candidates:
            for alpha_24h in alpha_candidates:
                candidate = BlendConfig(
                    w24=float(w24),
                    w48=float(w48),
                    alpha_24h=float(alpha_24h),
                    dist_cutoff=best_config.dist_cutoff,
                    sigmoid_threshold=best_config.sigmoid_threshold,
                    sigmoid_scale=best_config.sigmoid_scale,
                    use_sigmoid_72h=best_config.use_sigmoid_72h,
                    zero_far_predictions=best_config.zero_far_predictions,
                )
                metric = evaluate_baseline_config(
                    train_df=train_df,
                    gbsa_oof=gbsa_oof,
                    lgb_oof_matrix=lgb_oof_matrix,
                    blend_config=candidate,
                )
                if metric["hybrid_score"] > best_metric["hybrid_score"]:
                    best_config = candidate
                    best_metric = metric

    threshold_candidates = [5200.0, 5300.0, 5400.0, 5450.0, 5500.0, 5600.0]
    scale_candidates = [35.0, 50.0, 75.0, 100.0]
    cutoff_candidates = [4500.0, 4750.0, 5000.0, 5250.0, 5500.0]

    for use_sigmoid_72h in [True, False]:
        for cutoff in cutoff_candidates:
            for threshold in threshold_candidates:
                for scale in scale_candidates:
                    candidate = BlendConfig(
                        w24=best_config.w24,
                        w48=best_config.w48,
                        alpha_24h=best_config.alpha_24h,
                        dist_cutoff=float(cutoff),
                        sigmoid_threshold=float(threshold),
                        sigmoid_scale=float(scale),
                        use_sigmoid_72h=use_sigmoid_72h,
                        zero_far_predictions=best_config.zero_far_predictions,
                    )
                    metric = evaluate_baseline_config(
                        train_df=train_df,
                        gbsa_oof=gbsa_oof,
                        lgb_oof_matrix=lgb_oof_matrix,
                        blend_config=candidate,
                    )
                    if metric["hybrid_score"] > best_metric["hybrid_score"]:
                        best_config = candidate
                        best_metric = metric

    if verbose:
        print("Best baseline postprocess:", best_metric)

    return BaselineSearchResult(
        blend_config=best_config,
        metric_report=best_metric,
    )


def build_group_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    distance_values = frame["dist_min_ci_0_5h"].to_numpy(dtype=float)
    low_resolution = (
        (frame["low_temporal_resolution_0_5h"].to_numpy(dtype=float) > 0.5)
        | (frame["num_perimeters_0_5h"].to_numpy(dtype=float) <= 1.0)
    )
    return {
        "low_resolution": low_resolution,
        "near_distance": distance_values < 5000.0,
        "mid_distance": (distance_values >= 5000.0) & (distance_values < 10000.0),
        "far_distance": distance_values >= 10000.0,
    }


def apply_grouped_two_model_blend(
    primary_predictions: np.ndarray,
    secondary_predictions: np.ndarray,
    global_weight: float,
    group_weights: dict[str, float] | None = None,
    group_masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    blended = global_weight * primary_predictions + (1.0 - global_weight) * secondary_predictions
    if group_weights and group_masks:
        for group_name, weight in group_weights.items():
            mask = group_masks[group_name]
            blended[mask] = (
                weight * primary_predictions[mask] + (1.0 - weight) * secondary_predictions[mask]
            )
    return enforce_monotonicity(blended)


def optimize_two_model_blend(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    primary_oof: np.ndarray,
    secondary_oof: np.ndarray,
    primary_test: np.ndarray,
    secondary_test: np.ndarray,
    weight_grid: np.ndarray | None = None,
    min_group_size: int = 20,
    allow_group_overrides: bool = True,
    verbose: bool = True,
) -> TwoModelBlendResult:
    weights = weight_grid if weight_grid is not None else np.arange(0.0, 1.01, 0.05)
    best_weight = 0.5
    best_oof = blend_two_model_predictions(primary_oof, secondary_oof, best_weight)
    best_metric = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=best_oof,
    ).to_dict()

    for weight in weights:
        candidate_oof = blend_two_model_predictions(primary_oof, secondary_oof, float(weight))
        candidate_metric = compute_metric_report(
            time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
            event_values=train_df["event"].to_numpy(dtype=int),
            prediction_matrix=candidate_oof,
        ).to_dict()
        if candidate_metric["hybrid_score"] > best_metric["hybrid_score"]:
            best_weight = float(weight)
            best_metric = candidate_metric
            best_oof = candidate_oof

    group_weights: dict[str, float] = {}
    train_group_masks = build_group_masks(train_df)
    test_group_masks = build_group_masks(test_df)

    if allow_group_overrides:
        for group_name, group_mask in train_group_masks.items():
            if group_mask.sum() < min_group_size or (~group_mask).sum() < min_group_size:
                continue

            for weight in weights:
                candidate_group_weights = {**group_weights, group_name: float(weight)}
                candidate_oof = apply_grouped_two_model_blend(
                    primary_predictions=primary_oof,
                    secondary_predictions=secondary_oof,
                    global_weight=best_weight,
                    group_weights=candidate_group_weights,
                    group_masks=train_group_masks,
                )
                candidate_metric = compute_metric_report(
                    time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
                    event_values=train_df["event"].to_numpy(dtype=int),
                    prediction_matrix=candidate_oof,
                ).to_dict()
                if candidate_metric["hybrid_score"] > best_metric["hybrid_score"]:
                    group_weights = candidate_group_weights
                    best_metric = candidate_metric
                    best_oof = candidate_oof

    blended_test = apply_grouped_two_model_blend(
        primary_predictions=primary_test,
        secondary_predictions=secondary_test,
        global_weight=best_weight,
        group_weights=group_weights,
        group_masks=test_group_masks if group_weights else None,
    )

    if verbose:
        print("Best two-model blend:", best_metric)

    return TwoModelBlendResult(
        global_weight=best_weight,
        group_weights=group_weights,
        metric_report=best_metric,
        oof_predictions=best_oof,
        test_predictions=blended_test,
    )
