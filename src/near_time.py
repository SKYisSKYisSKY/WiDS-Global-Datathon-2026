from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data import ensure_directory, load_train_test, save_json
from src.features import create_features
from src.metrics import compute_metric_report
from src.postprocess import enforce_monotonicity

NEAR_TIME_FEATURES = [
    "dist_km",
    "log_distance",
    "closing_speed_m_per_h",
    "radial_growth_rate_m_per_h",
    "alignment_abs",
    "eta_effective",
    "log_eta",
    "area_growth_rate_ha_per_h",
    "num_perimeters_0_5h",
    "near_speed_rank",
    "event_start_hour",
    "is_afternoon",
    "fire_urgency",
    "area_first_ha",
    "fire_radius_km",
]

NEAR_TIME_HORIZON_CONFIGS = {
    12: {
        "max_depth": 2,
        "learning_rate": 0.05,
        "n_estimators": 180,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 1.0,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },
    24: {
        "max_depth": 2,
        "learning_rate": 0.05,
        "n_estimators": 220,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 1.0,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "gamma": 0.0,
    },
    48: {
        "max_depth": 2,
        "learning_rate": 0.04,
        "n_estimators": 220,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1.0,
        "reg_alpha": 0.3,
        "reg_lambda": 3.0,
        "gamma": 0.0,
    },
}

NEAR_TIME_SEEDS_FULL = [123, 456, 789, 2025, 2026, 2033, 2041, 2047]
NEAR_TIME_SEEDS_FAST = [123, 456, 789]

NEAR_TIME_MONOTONE_SIGNS = {
    "dist_km": -1,
    "log_distance": -1,
    "closing_speed_m_per_h": 1,
    "radial_growth_rate_m_per_h": 1,
    "alignment_abs": 1,
    "eta_effective": -1,
    "log_eta": -1,
    "area_growth_rate_ha_per_h": 1,
    "num_perimeters_0_5h": 1,
    "near_speed_rank": 1,
    "fire_urgency": 1,
    "area_first_ha": 1,
    "fire_radius_km": 1,
}


@dataclass
class NearTimeConfig:
    features: list[str] = field(default_factory=lambda: list(NEAR_TIME_FEATURES))
    horizon_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(NEAR_TIME_HORIZON_CONFIGS)
    )
    seeds: list[int] = field(default_factory=lambda: list(NEAR_TIME_SEEDS_FULL))
    fit_threshold_m: float = 5000.0
    gate_threshold_m: float = 5000.0
    gate_softness_m: float = 0.0
    max_splits: int = 5
    use_monotone_constraints: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.features,
            "horizon_configs": self.horizon_configs,
            "seeds": self.seeds,
            "fit_threshold_m": self.fit_threshold_m,
            "gate_threshold_m": self.gate_threshold_m,
            "gate_softness_m": self.gate_softness_m,
            "max_splits": self.max_splits,
            "use_monotone_constraints": self.use_monotone_constraints,
        }


def _build_monotone_constraints(columns: list[str]) -> str:
    signs = [NEAR_TIME_MONOTONE_SIGNS.get(column, 0) for column in columns]
    return "(" + ",".join(str(sign) for sign in signs) + ")"


def _build_gate(distance_values_m: np.ndarray, threshold_m: float, softness_m: float) -> np.ndarray:
    if softness_m <= 0.0:
        return (distance_values_m < threshold_m).astype(float)
    scaled = (threshold_m - distance_values_m) / softness_m
    scaled = np.clip(scaled, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def _build_model(config: dict[str, Any], columns: list[str], seed: int, use_monotone: bool) -> XGBClassifier:
    kwargs = dict(config)
    if use_monotone:
        kwargs["monotone_constraints"] = _build_monotone_constraints(columns)
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        random_state=seed,
        **kwargs,
    )


def _class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=2)
    total = max(int(counts.sum()), 1)
    weights = np.ones_like(labels, dtype=float)
    for target in [0, 1]:
        if counts[target] > 0:
            weights[labels == target] = total / (2.0 * counts[target])
    return weights


def _select_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    available = [feature for feature in features if feature in frame.columns]
    return frame[available].copy()


def train_near_time_pipeline(
    data_dir: str | Path | None = None,
    config: NearTimeConfig | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    near_config = config or NearTimeConfig()
    train_df, test_df = load_train_test(data_dir)
    train_features = create_features(train_df, fit_df=train_df, add_stack_features=True)
    test_features = create_features(test_df, fit_df=train_df, add_stack_features=True)

    X_train = _select_features(train_features, near_config.features)
    X_test = _select_features(test_features, near_config.features)
    distance_train = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float)
    distance_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float)

    fit_near_mask = distance_train < near_config.fit_threshold_m
    fit_index = np.where(fit_near_mask)[0]
    fit_times = train_df.loc[fit_near_mask, "time_to_hit_hours"].to_numpy(dtype=float)

    raw_oof = np.zeros((len(train_df), 4), dtype=float)
    raw_test = np.zeros((len(test_df), 4), dtype=float)

    horizon_to_column = {12: 0, 24: 1, 48: 2}
    for horizon, column_index in horizon_to_column.items():
        labels = (fit_times <= float(horizon)).astype(int)
        class_counts = np.bincount(labels, minlength=2)
        min_class_count = int(class_counts.min())
        n_splits = max(2, min(near_config.max_splits, min_class_count))

        horizon_oof = np.zeros(len(fit_index), dtype=float)
        horizon_test = np.zeros(len(test_df), dtype=float)
        for seed in near_config.seeds:
            seed_oof = np.zeros(len(fit_index), dtype=float)
            seed_test = np.zeros(len(test_df), dtype=float)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for train_fold, valid_fold in cv.split(fit_index, labels):
                train_index = fit_index[train_fold]
                valid_index = fit_index[valid_fold]
                fold_labels = labels[train_fold]
                fold_weight = _class_weights(fold_labels)
                model = _build_model(
                    config=near_config.horizon_configs[horizon],
                    columns=list(X_train.columns),
                    seed=seed,
                    use_monotone=near_config.use_monotone_constraints,
                )
                model.fit(
                    X_train.iloc[train_index],
                    labels[train_fold],
                    sample_weight=fold_weight,
                )
                seed_oof[valid_fold] = model.predict_proba(X_train.iloc[valid_index])[:, 1]
                seed_test += model.predict_proba(X_test)[:, 1] / float(n_splits)

            horizon_oof += seed_oof
            horizon_test += seed_test

        raw_oof[fit_index, column_index] = horizon_oof / float(len(near_config.seeds))
        raw_test[:, column_index] = horizon_test / float(len(near_config.seeds))
        if verbose:
            print(f"Near-time {horizon}h complete ({len(near_config.seeds)} seeds, {n_splits} folds)")

    raw_oof[:, 3] = 1.0
    raw_test[:, 3] = 1.0

    gate_train = _build_gate(
        distance_values_m=distance_train,
        threshold_m=near_config.gate_threshold_m,
        softness_m=near_config.gate_softness_m,
    )
    gate_test = _build_gate(
        distance_values_m=distance_test,
        threshold_m=near_config.gate_threshold_m,
        softness_m=near_config.gate_softness_m,
    )

    oof_predictions = raw_oof * gate_train[:, None]
    test_predictions = raw_test * gate_test[:, None]
    oof_predictions = enforce_monotonicity(oof_predictions)
    test_predictions = enforce_monotonicity(test_predictions)

    metric_report = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=oof_predictions,
    )
    if verbose:
        print("Near-time metric:", metric_report.to_dict())

    payload = {
        "oof_predictions": oof_predictions,
        "test_predictions": test_predictions,
        "raw_oof": raw_oof,
        "raw_test": raw_test,
        "gate_train": gate_train,
        "gate_test": gate_test,
    }

    if output_dir is not None:
        resolved_dir = ensure_directory(output_dir)
        np.savez_compressed(resolved_dir / "predictions.npz", **payload)
        save_json(
            {
                "config": near_config.to_dict(),
                "metric_report": metric_report.to_dict(),
            },
            resolved_dir / "config.json",
        )

    return payload
