from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sksurv.metrics import concordance_index_censored

HORIZON_TO_INDEX = {12: 0, 24: 1, 48: 2, 72: 3}
BRIER_HORIZONS = (24, 48, 72)
BRIER_WEIGHTS = (0.3, 0.4, 0.3)
TAIL_TIME = 96.0


@dataclass
class MetricReport:
    hybrid_score: float
    c_index: float
    weighted_brier: float
    brier_24h: float
    brier_48h: float
    brier_72h: float

    def to_dict(self) -> dict[str, float]:
        return {
            "hybrid_score": float(self.hybrid_score),
            "c_index": float(self.c_index),
            "weighted_brier": float(self.weighted_brier),
            "brier_24h": float(self.brier_24h),
            "brier_48h": float(self.brier_48h),
            "brier_72h": float(self.brier_72h),
        }


def make_binary_target(
    time_values: np.ndarray, event_values: np.ndarray, horizon: float
) -> tuple[np.ndarray, np.ndarray]:
    unknown = (event_values == 0) & (time_values < horizon)
    labels = ((event_values == 1) & (time_values <= horizon)).astype(float)
    return labels, ~unknown


def compute_ipcw_weights(
    time_values: np.ndarray, event_values: np.ndarray, horizon: float
) -> np.ndarray:
    unique_times = np.sort(np.unique(time_values))
    survival = np.ones(len(unique_times), dtype=float)

    for index, current_time in enumerate(unique_times):
        at_risk = (time_values >= current_time).sum()
        censored_at_time = ((time_values == current_time) & (event_values == 0)).sum()
        if at_risk > 0:
            survival[index] = 1 - censored_at_time / at_risk
        if index > 0:
            survival[index] *= survival[index - 1]

    def censor_survival(query_time: float) -> float:
        lookup = np.searchsorted(unique_times, query_time, side="right") - 1
        return max(survival[lookup], 0.01) if lookup >= 0 else 1.0

    weights = np.ones(len(time_values), dtype=float)
    for index, current_time in enumerate(time_values):
        if event_values[index] == 1 and current_time <= horizon:
            weights[index] = 1.0 / censor_survival(current_time)
        elif current_time >= horizon:
            weights[index] = 1.0 / censor_survival(horizon)
    return weights


def brier_score_at_horizon(
    time_values: np.ndarray,
    event_values: np.ndarray,
    predictions: np.ndarray,
    horizon: float,
) -> float:
    labels, known_mask = make_binary_target(time_values, event_values, horizon)
    if not np.any(known_mask):
        return float("nan")

    clipped_predictions = np.clip(predictions[known_mask], 0.0, 1.0)
    return float(np.mean((clipped_predictions - labels[known_mask]) ** 2))


def weighted_brier_score(
    time_values: np.ndarray,
    event_values: np.ndarray,
    prediction_matrix: np.ndarray,
    horizons: tuple[int, int, int] = BRIER_HORIZONS,
    weights: tuple[float, float, float] = BRIER_WEIGHTS,
) -> tuple[float, dict[int, float]]:
    per_horizon: dict[int, float] = {}
    weighted_total = 0.0
    for horizon, weight in zip(horizons, weights):
        column_index = HORIZON_TO_INDEX[horizon]
        score = brier_score_at_horizon(
            time_values=time_values,
            event_values=event_values,
            predictions=prediction_matrix[:, column_index],
            horizon=horizon,
        )
        per_horizon[horizon] = score
        weighted_total += weight * score
    return float(weighted_total), per_horizon


def probabilities_to_risk_score(prediction_matrix: np.ndarray) -> np.ndarray:
    cumulative = np.clip(prediction_matrix, 0.0, 1.0).copy()
    cumulative = np.maximum.accumulate(cumulative, axis=1)
    event_mass = np.column_stack(
        [
            cumulative[:, 0],
            cumulative[:, 1] - cumulative[:, 0],
            cumulative[:, 2] - cumulative[:, 1],
            cumulative[:, 3] - cumulative[:, 2],
            1.0 - cumulative[:, 3],
        ]
    )
    representative_times = np.array([12.0, 24.0, 48.0, 72.0, TAIL_TIME], dtype=float)
    expected_time = event_mass @ representative_times
    return -expected_time


def c_index_from_probabilities(
    time_values: np.ndarray, event_values: np.ndarray, prediction_matrix: np.ndarray
) -> float:
    risk_scores = probabilities_to_risk_score(prediction_matrix)
    c_index = concordance_index_censored(
        event_indicator=event_values.astype(bool),
        event_time=time_values.astype(float),
        estimate=risk_scores.astype(float),
    )[0]
    return float(c_index)


def compute_metric_report(
    time_values: np.ndarray, event_values: np.ndarray, prediction_matrix: np.ndarray
) -> MetricReport:
    weighted_brier, brier_by_horizon = weighted_brier_score(
        time_values=time_values,
        event_values=event_values,
        prediction_matrix=prediction_matrix,
    )
    c_index = c_index_from_probabilities(
        time_values=time_values,
        event_values=event_values,
        prediction_matrix=prediction_matrix,
    )
    hybrid_score = 0.3 * c_index + 0.7 * (1.0 - weighted_brier)
    return MetricReport(
        hybrid_score=float(hybrid_score),
        c_index=float(c_index),
        weighted_brier=float(weighted_brier),
        brier_24h=float(brier_by_horizon[24]),
        brier_48h=float(brier_by_horizon[48]),
        brier_72h=float(brier_by_horizon[72]),
    )
