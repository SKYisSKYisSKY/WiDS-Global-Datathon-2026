from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class BlendConfig:
    w24: float = 0.95
    w48: float = 0.45
    alpha_24h: float = 1.1
    dist_cutoff: float = 5000.0
    sigmoid_threshold: float = 5450.0
    sigmoid_scale: float = 50.0
    use_sigmoid_72h: bool = True
    zero_far_predictions: bool = True

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def sigmoid_pred(distance_values: np.ndarray, threshold: float, scale: float) -> np.ndarray:
    scaled = np.clip((distance_values - threshold) / scale, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(scaled))


def power_calibrate_column(
    prediction_matrix: np.ndarray, column_index: int, alpha: float
) -> np.ndarray:
    calibrated = np.clip(prediction_matrix.copy(), 0.0, 1.0)
    calibrated[:, column_index] = np.clip(calibrated[:, column_index] ** alpha, 0.0, 1.0)
    return calibrated


def enforce_monotonicity(prediction_matrix: np.ndarray) -> np.ndarray:
    result = np.clip(prediction_matrix.copy(), 0.0, 1.0)
    for column_index in range(1, result.shape[1]):
        result[:, column_index] = np.maximum(result[:, column_index], result[:, column_index - 1])
    return result


def apply_distance_cutoff(
    prediction_matrix: np.ndarray, distance_values: np.ndarray, cutoff: float
) -> np.ndarray:
    adjusted = prediction_matrix.copy()
    adjusted[distance_values >= cutoff, :] = 0.0
    return adjusted


def blend_baseline_predictions(
    gbsa_predictions: np.ndarray,
    lgb_prediction_matrix: np.ndarray,
    distance_values: np.ndarray,
    config: BlendConfig,
) -> np.ndarray:
    blended = power_calibrate_column(
        prediction_matrix=gbsa_predictions,
        column_index=1,
        alpha=config.alpha_24h,
    )

    for column_index, weight in [(1, config.w24), (2, config.w48)]:
        lgb_column = lgb_prediction_matrix[:, column_index]
        valid_mask = ~np.isnan(lgb_column)
        blended[valid_mask, column_index] = (
            weight * blended[valid_mask, column_index]
            + (1.0 - weight) * lgb_column[valid_mask]
        )

    if config.use_sigmoid_72h:
        blended[:, 3] = sigmoid_pred(
            distance_values=distance_values,
            threshold=config.sigmoid_threshold,
            scale=config.sigmoid_scale,
        )

    if config.zero_far_predictions:
        blended = apply_distance_cutoff(
            prediction_matrix=blended,
            distance_values=distance_values,
            cutoff=config.dist_cutoff,
        )

    return enforce_monotonicity(blended)


def blend_two_model_predictions(
    primary_predictions: np.ndarray,
    secondary_predictions: np.ndarray,
    primary_weight: float,
) -> np.ndarray:
    blended = primary_weight * primary_predictions + (1.0 - primary_weight) * secondary_predictions
    return enforce_monotonicity(blended)
