from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from src.data import (
    build_submission_frame,
    ensure_directory,
    load_train_test,
    save_dataframe,
    save_json,
)
from src.features import HORIZONS_PRED, FeatureBundle, split_model_frames
from src.metrics import compute_ipcw_weights, compute_metric_report, make_binary_target
from src.postprocess import enforce_monotonicity, sigmoid_pred

STACK_GBSA_CONFIGS = [
    {
        "learning_rate": 0.01,
        "subsample": 0.70,
        "max_depth": 3,
        "min_samples_leaf": 12,
        "min_samples_split": 3,
        "n_estimators": 1200,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.01,
        "subsample": 0.85,
        "max_depth": 3,
        "min_samples_leaf": 15,
        "min_samples_split": 3,
        "n_estimators": 1200,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.01,
        "subsample": 0.60,
        "max_depth": 3,
        "min_samples_leaf": 12,
        "min_samples_split": 3,
        "n_estimators": 1200,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.005,
        "subsample": 0.85,
        "max_depth": 3,
        "min_samples_leaf": 12,
        "min_samples_split": 3,
        "n_estimators": 2000,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.01,
        "subsample": 0.85,
        "max_depth": 3,
        "min_samples_leaf": 20,
        "min_samples_split": 3,
        "n_estimators": 1400,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.008,
        "subsample": 0.75,
        "max_depth": 2,
        "min_samples_leaf": 15,
        "min_samples_split": 4,
        "n_estimators": 1500,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.015,
        "subsample": 0.70,
        "max_depth": 3,
        "min_samples_leaf": 10,
        "min_samples_split": 3,
        "n_estimators": 1000,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.005,
        "subsample": 0.90,
        "max_depth": 3,
        "min_samples_leaf": 18,
        "min_samples_split": 5,
        "n_estimators": 2500,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.01,
        "subsample": 0.80,
        "max_depth": 4,
        "min_samples_leaf": 12,
        "min_samples_split": 3,
        "n_estimators": 1200,
        "dropout_rate": 0.0,
    },
    {
        "learning_rate": 0.02,
        "subsample": 0.65,
        "max_depth": 3,
        "min_samples_leaf": 10,
        "min_samples_split": 3,
        "n_estimators": 800,
        "dropout_rate": 0.0,
    },
]

STACK_GBSA_SEEDS_FULL = [
    123,
    456,
    789,
    777,
    666,
    1511,
    1523,
    2025,
    2026,
    2033,
    279,
    239,
    70,
    77,
    31,
    2024,
    2077,
    3077,
    123456,
    654321,
    4640,
    841,
    7755,
    8525,
    2701,
    8817,
    8864,
    4085,
    8919,
    934,
    4746,
    1699,
    7401,
    7826,
    4098,
    2921,
    1204,
    2752,
    8384,
    1284,
]
STACK_GBSA_SEEDS_FAST = list(range(42, 52))

STACK_COX_ALPHAS = [0.001, 0.01, 0.05, 0.10, 0.50, 1.00, 2.00]
STACK_COX_SEEDS_FULL = [
    123,
    456,
    789,
    777,
    666,
    1511,
    1523,
    2025,
    2026,
    2033,
    279,
    239,
    70,
    77,
    31,
    2024,
    2077,
    3077,
    123456,
    654321,
]
STACK_COX_SEEDS_FAST = [123, 456, 789]

STACK_RSF_CONFIGS = [
    {"n_estimators": 200, "min_samples_leaf": 12, "max_features": "sqrt", "max_depth": None},
    {"n_estimators": 200, "min_samples_leaf": 18, "max_features": "sqrt", "max_depth": None},
    {"n_estimators": 200, "min_samples_leaf": 12, "max_features": 0.5, "max_depth": 5},
]
STACK_RSF_SEEDS_FULL = [
    123,
    456,
    789,
    777,
    666,
    1511,
    1523,
    2025,
    2026,
    2033,
    279,
    239,
    70,
    77,
    31,
]
STACK_RSF_SEEDS_FAST = [123, 456, 789]

STACK_NEAR_LGB_SEEDS_FULL = [
    123,
    456,
    789,
    777,
    666,
    1511,
    1523,
    2025,
    2026,
    2033,
    279,
    239,
    70,
    77,
    31,
    2024,
    2077,
    3077,
    123456,
    654321,
    2034,
    2035,
    2036,
    1984,
    1991,
    3255,
    1011,
    6241,
    2790,
    6847,
]
STACK_FAR_LGB_SEEDS_FULL = [
    8141,
    7752,
    432,
    906,
    6217,
    7785,
    1603,
    7609,
    965,
    2506,
    3771,
    7080,
    4963,
    7939,
    2751,
    473,
    339,
    3675,
    5535,
    4760,
    123,
    456,
    789,
    777,
    666,
    1511,
    1523,
    2025,
    2026,
    2033,
]
STACK_LGB_SEEDS_FAST = list(range(42, 52))

STACK_COX_FEATURES = [
    "dist_km",
    "log_distance",
    "inv_distance",
    "closing_speed_m_per_h",
    "radial_growth_rate_m_per_h",
    "alignment_abs",
    "threat_score",
    "log_eta",
    "eta_effective",
    "area_to_dist_ratio",
    "fire_radius_km",
    "num_perimeters_0_5h",
    "has_movement",
    "near_speed_rank",
    "far_threat_rank",
    "is_summer",
    "is_afternoon",
    "zone_near",
    "zone_far",
]

STACK_NEAR_LGB_FEATURES = [
    "closing_speed_m_per_h",
    "radial_growth_rate_m_per_h",
    "alignment_abs",
    "num_perimeters_0_5h",
    "area_growth_rate_ha_per_h",
    "eta_effective",
    "log_eta",
    "dist_km",
    "threat_score",
    "near_speed_rank",
    "event_start_hour",
    "is_afternoon",
    "fire_urgency",
    "area_first_ha",
    "fire_radius_km",
]

STACK_FAR_LGB_FEATURES = [
    "dist_km",
    "log_distance",
    "inv_distance",
    "closing_speed_m_per_h",
    "alignment_abs",
    "threat_score",
    "log_eta",
    "eta_effective",
    "area_to_dist_ratio",
    "num_perimeters_0_5h",
    "far_threat_rank",
    "is_summer",
    "zone_far",
]

STACK_NEAR_LGB_CONFIGS = {
    24: {
        "max_depth": 2,
        "learning_rate": 0.04,
        "n_estimators": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 4,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "num_leaves": 4,
    },
    48: {
        "max_depth": 2,
        "learning_rate": 0.05,
        "n_estimators": 150,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 3,
        "reg_alpha": 0.3,
        "reg_lambda": 1.0,
        "num_leaves": 4,
    },
}

STACK_FAR_LGB_CONFIGS = {
    24: {
        "max_depth": 2,
        "learning_rate": 0.03,
        "n_estimators": 200,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "min_child_samples": 8,
        "reg_alpha": 1.0,
        "reg_lambda": 3.0,
        "num_leaves": 4,
    },
    48: {
        "max_depth": 2,
        "learning_rate": 0.05,
        "n_estimators": 150,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 6,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "num_leaves": 4,
    },
}

DEFAULT_TRI_NOTEBOOK_WEIGHTS = {
    "12": {
        "near": {"gbsa": 0.76, "cox": 0.12, "rsf": 0.02, "lgb": 0.10},
        "far": {"gbsa": 1.0, "cox": 0.0, "rsf": 0.0, "lgb": 0.0},
    },
    "24": {
        "near": {"gbsa": 0.82, "cox": 0.14, "rsf": 0.02, "lgb": 0.02},
        "far": {"gbsa": 0.62, "cox": 0.25, "rsf": 0.06, "lgb": 0.07},
    },
    "48": {
        "near": {"gbsa": 0.73, "cox": 0.16, "rsf": 0.03, "lgb": 0.08},
        "far": {"gbsa": 0.35, "cox": 0.22, "rsf": 0.06, "lgb": 0.37},
    },
}


@dataclass
class StackedSurvivalConfig:
    gbsa_configs: list[dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(STACK_GBSA_CONFIGS))
    gbsa_seeds: list[int] = field(default_factory=lambda: list(STACK_GBSA_SEEDS_FULL))
    cox_alphas: list[float] = field(default_factory=lambda: list(STACK_COX_ALPHAS))
    cox_seeds: list[int] = field(default_factory=lambda: list(STACK_COX_SEEDS_FULL))
    rsf_configs: list[dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(STACK_RSF_CONFIGS))
    rsf_seeds: list[int] = field(default_factory=lambda: list(STACK_RSF_SEEDS_FULL))
    near_lgb_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(STACK_NEAR_LGB_CONFIGS)
    )
    far_lgb_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(STACK_FAR_LGB_CONFIGS)
    )
    near_lgb_seeds: list[int] = field(default_factory=lambda: list(STACK_NEAR_LGB_SEEDS_FULL))
    far_lgb_seeds: list[int] = field(default_factory=lambda: list(STACK_FAR_LGB_SEEDS_FULL))
    cox_features: list[str] = field(default_factory=lambda: list(STACK_COX_FEATURES))
    near_lgb_features: list[str] = field(default_factory=lambda: list(STACK_NEAR_LGB_FEATURES))
    far_lgb_features: list[str] = field(default_factory=lambda: list(STACK_FAR_LGB_FEATURES))
    blend_weights: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_TRI_NOTEBOOK_WEIGHTS)
    )
    n_splits: int = 5
    strat_threshold: float = 5000.0
    power_cal_24: float = 1.1
    p72_mode: str = "constant1"
    lock_near_weights: bool = True
    search_far_weights: bool = False
    search_p72_mode: bool = False
    search_power_cal_24: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "gbsa_configs": self.gbsa_configs,
            "gbsa_seeds": self.gbsa_seeds,
            "cox_alphas": self.cox_alphas,
            "cox_seeds": self.cox_seeds,
            "rsf_configs": self.rsf_configs,
            "rsf_seeds": self.rsf_seeds,
            "near_lgb_configs": self.near_lgb_configs,
            "far_lgb_configs": self.far_lgb_configs,
            "near_lgb_seeds": self.near_lgb_seeds,
            "far_lgb_seeds": self.far_lgb_seeds,
            "cox_features": self.cox_features,
            "near_lgb_features": self.near_lgb_features,
            "far_lgb_features": self.far_lgb_features,
            "blend_weights": self.blend_weights,
            "n_splits": self.n_splits,
            "strat_threshold": self.strat_threshold,
            "power_cal_24": self.power_cal_24,
            "p72_mode": self.p72_mode,
            "lock_near_weights": self.lock_near_weights,
            "search_far_weights": self.search_far_weights,
            "search_p72_mode": self.search_p72_mode,
            "search_power_cal_24": self.search_power_cal_24,
        }


@dataclass
class StackedSurvivalArtifacts:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    features: FeatureBundle
    config: StackedSurvivalConfig
    oof_gbsa: np.ndarray
    test_gbsa: np.ndarray
    oof_cox: np.ndarray
    test_cox: np.ndarray
    oof_rsf: np.ndarray
    test_rsf: np.ndarray
    oof_lgb_near: np.ndarray
    test_lgb_near: np.ndarray
    oof_lgb_far: np.ndarray
    test_lgb_far: np.ndarray
    oof_predictions: np.ndarray
    test_predictions: np.ndarray
    metric_report: dict[str, float]
    blend_weights: dict[str, dict[str, dict[str, float]]]


def _select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in frame.columns]
    return frame[available].copy()


def _get_surv_predictions(model, frame: pd.DataFrame) -> np.ndarray:
    survival_functions = model.predict_survival_function(frame)
    predictions = np.empty((len(survival_functions), len(HORIZONS_PRED)), dtype=float)
    for row_index, survival_function in enumerate(survival_functions):
        time_min, time_max = survival_function.domain
        predictions[row_index, :] = survival_function(
            np.clip(HORIZONS_PRED.astype(float), time_min, time_max)
        )
    return 1.0 - predictions


def _build_scaled_frames(
    train_frame: pd.DataFrame, test_frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaler = StandardScaler()
    scaled_train = pd.DataFrame(
        scaler.fit_transform(train_frame),
        columns=train_frame.columns,
        index=train_frame.index,
    )
    scaled_test = pd.DataFrame(
        scaler.transform(test_frame),
        columns=test_frame.columns,
        index=test_frame.index,
    )
    return scaled_train.clip(-8.0, 8.0), scaled_test.clip(-8.0, 8.0)


def _fill_matrix_column(prediction_matrix: np.ndarray, column_index: int, values: np.ndarray) -> None:
    prediction_matrix[:, column_index] = np.asarray(values, dtype=float)


def _predict_constant_matrix(row_count: int, constant_value: float) -> np.ndarray:
    return np.full((row_count, len(HORIZONS_PRED)), constant_value, dtype=float)


def train_gbsa_stack(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: StackedSurvivalConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_surv = Surv.from_arrays(event=event_values.astype(bool), time=time_values.astype(float))
    n_train = len(X_train)
    n_test = len(X_test)
    oof_sum = np.zeros((n_train, 4), dtype=float)
    test_sum = np.zeros((n_test, 4), dtype=float)
    model_count = 0
    start = perf_counter()

    for config_index, gbsa_config in enumerate(config.gbsa_configs, start=1):
        for seed in config.gbsa_seeds:
            cv = StratifiedKFold(
                n_splits=config.n_splits,
                shuffle=True,
                random_state=seed,
            )
            seed_oof = np.zeros((n_train, 4), dtype=float)
            seed_test = np.zeros((n_test, 4), dtype=float)
            for train_index, valid_index in cv.split(X_train, event_values):
                model = GradientBoostingSurvivalAnalysis(
                    **{**gbsa_config, "random_state": seed}
                )
                model.fit(X_train.iloc[train_index], y_surv[train_index])
                seed_oof[valid_index] = _get_surv_predictions(model, X_train.iloc[valid_index])
                seed_test += _get_surv_predictions(model, X_test) / config.n_splits

            oof_sum += seed_oof
            test_sum += seed_test
            model_count += 1

        if verbose:
            elapsed = (perf_counter() - start) / 60.0
            print(
                f"Stack GBSA cfg {config_index}/{len(config.gbsa_configs)} complete "
                f"[{model_count}/{len(config.gbsa_configs) * len(config.gbsa_seeds)}, {elapsed:.1f}m]"
            )

    return oof_sum / float(model_count), test_sum / float(model_count)


def train_cox_stack(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: StackedSurvivalConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_surv = Surv.from_arrays(event=event_values.astype(bool), time=time_values.astype(float))
    n_train = len(X_train)
    n_test = len(X_test)
    oof_sum = np.zeros((n_train, 4), dtype=float)
    test_sum = np.zeros((n_test, 4), dtype=float)
    model_count = 0

    scaled_train, scaled_test = _build_scaled_frames(X_train, X_test)

    for alpha in config.cox_alphas:
        for seed in config.cox_seeds:
            cv = StratifiedKFold(
                n_splits=config.n_splits,
                shuffle=True,
                random_state=seed,
            )
            seed_oof = np.zeros((n_train, 4), dtype=float)
            seed_test_sum = np.zeros((n_test, 4), dtype=float)
            successful_folds = 0
            for train_index, valid_index in cv.split(scaled_train, event_values):
                model = CoxPHSurvivalAnalysis(alpha=alpha)
                try:
                    model.fit(scaled_train.iloc[train_index], y_surv[train_index])
                    seed_oof[valid_index] = _get_surv_predictions(model, scaled_train.iloc[valid_index])
                    seed_test_sum += _get_surv_predictions(model, scaled_test)
                    successful_folds += 1
                except Exception:
                    continue

            if successful_folds == 0:
                continue

            full_model = CoxPHSurvivalAnalysis(alpha=alpha)
            try:
                full_model.fit(scaled_train, y_surv)
                predicted_rows = np.any(seed_oof > 0, axis=1)
                if (~predicted_rows).any():
                    seed_oof[~predicted_rows] = _get_surv_predictions(
                        full_model, scaled_train.iloc[~predicted_rows]
                    )
            except Exception:
                seed_oof[~np.any(seed_oof > 0, axis=1)] = 0.5

            oof_sum += seed_oof
            test_sum += seed_test_sum / float(successful_folds)
            model_count += 1

        if verbose:
            print(f"Stack Cox alpha={alpha} complete")

    if model_count == 0:
        raise RuntimeError("All Cox models failed.")

    return oof_sum / float(model_count), test_sum / float(model_count)


def train_rsf_stack(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: StackedSurvivalConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_surv = Surv.from_arrays(event=event_values.astype(bool), time=time_values.astype(float))
    n_train = len(X_train)
    n_test = len(X_test)
    oof_sum = np.zeros((n_train, 4), dtype=float)
    test_sum = np.zeros((n_test, 4), dtype=float)
    model_count = 0

    for config_index, rsf_config in enumerate(config.rsf_configs, start=1):
        for seed in config.rsf_seeds:
            cv = StratifiedKFold(
                n_splits=config.n_splits,
                shuffle=True,
                random_state=seed,
            )
            seed_oof = np.zeros((n_train, 4), dtype=float)
            seed_test = np.zeros((n_test, 4), dtype=float)
            for train_index, valid_index in cv.split(X_train, event_values):
                model = RandomSurvivalForest(
                    **{**rsf_config, "random_state": seed, "n_jobs": -1}
                )
                model.fit(X_train.iloc[train_index], y_surv[train_index])
                seed_oof[valid_index] = _get_surv_predictions(model, X_train.iloc[valid_index])
                seed_test += _get_surv_predictions(model, X_test) / config.n_splits

            oof_sum += seed_oof
            test_sum += seed_test
            model_count += 1

        if verbose:
            print(f"Stack RSF cfg {config_index}/{len(config.rsf_configs)} complete")

    return oof_sum / float(model_count), test_sum / float(model_count)


def train_zone_lgb_stack(
    train_processed: pd.DataFrame,
    test_processed: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: StackedSurvivalConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_train = len(train_processed)
    n_test = len(test_processed)
    oof_near = np.full((n_train, 4), np.nan, dtype=float)
    test_near = np.full((n_test, 4), np.nan, dtype=float)
    oof_far = np.full((n_train, 4), np.nan, dtype=float)
    test_far = np.full((n_test, 4), np.nan, dtype=float)

    near_train = _select_columns(train_processed, config.near_lgb_features)
    near_test = _select_columns(test_processed, config.near_lgb_features)
    far_train = _select_columns(train_processed, config.far_lgb_features)
    far_test = _select_columns(test_processed, config.far_lgb_features)

    zone_specs = [
        ("near", near_train, near_test, config.near_lgb_configs, config.near_lgb_seeds, oof_near, test_near),
        ("far", far_train, far_test, config.far_lgb_configs, config.far_lgb_seeds, oof_far, test_far),
    ]

    for horizon in [24, 48]:
        labels, valid_mask = make_binary_target(time_values, event_values, horizon)
        valid_index = np.where(valid_mask)[0]
        column_index = 1 if horizon == 24 else 2

        for zone_name, X_train, X_test, cfg_map, seeds, oof_matrix, test_matrix in zone_specs:
            config_for_zone = cfg_map[horizon]
            all_oof = np.zeros(n_train, dtype=float)
            all_test = np.zeros(n_test, dtype=float)
            successful_models = 0

            for seed in seeds:
                seed_oof = np.zeros(n_train, dtype=float)
                seed_predicted = np.zeros(n_train, dtype=bool)
                seed_test = np.zeros(n_test, dtype=float)
                cv = StratifiedKFold(
                    n_splits=config.n_splits,
                    shuffle=True,
                    random_state=seed,
                )
                for train_fold, valid_fold in cv.split(valid_index, labels[valid_mask]):
                    train_index = valid_index[train_fold]
                    fold_valid_index = valid_index[valid_fold]
                    sample_weight = compute_ipcw_weights(
                        time_values=time_values[train_index],
                        event_values=event_values[train_index],
                        horizon=horizon,
                    )
                    model = lgb.LGBMClassifier(
                        **config_for_zone,
                        objective="binary",
                        random_state=seed,
                        verbose=-1,
                    )
                    model.fit(
                        X_train.iloc[train_index],
                        labels[train_index],
                        sample_weight=sample_weight,
                    )
                    seed_oof[fold_valid_index] = model.predict_proba(X_train.iloc[fold_valid_index])[:, 1]
                    seed_predicted[fold_valid_index] = True
                    seed_test += model.predict_proba(X_test)[:, 1] / config.n_splits

                full_weight = compute_ipcw_weights(
                    time_values=time_values[valid_index],
                    event_values=event_values[valid_index],
                    horizon=horizon,
                )
                full_model = lgb.LGBMClassifier(
                    **config_for_zone,
                    objective="binary",
                    random_state=seed,
                    verbose=-1,
                )
                full_model.fit(
                    X_train.iloc[valid_index],
                    labels[valid_index],
                    sample_weight=full_weight,
                )
                missing_index = np.where(~seed_predicted)[0]
                if missing_index.size > 0:
                    seed_oof[missing_index] = full_model.predict_proba(X_train.iloc[missing_index])[:, 1]

                all_oof += seed_oof
                all_test += seed_test
                successful_models += 1

            oof_matrix[:, column_index] = all_oof / float(successful_models)
            test_matrix[:, column_index] = all_test / float(successful_models)

            if verbose:
                print(f"Stack zone-lgb {zone_name} {horizon}h complete ({successful_models} models)")

    return oof_near, test_near, oof_far, test_far


def _power_calibrate_24h(predictions: np.ndarray, alpha: float) -> np.ndarray:
    calibrated = np.clip(predictions.copy(), 0.0, 1.0)
    calibrated[:, 1] = np.clip(calibrated[:, 1] ** alpha, 0.0, 1.0)
    return calibrated


def build_zone_stacked_predictions(
    gbsa_predictions: np.ndarray,
    cox_predictions: np.ndarray,
    rsf_predictions: np.ndarray,
    lgb_near_predictions: np.ndarray,
    lgb_far_predictions: np.ndarray,
    distance_values: np.ndarray,
    near_mask: np.ndarray,
    blend_weights: dict[str, dict[str, dict[str, float]]],
    power_cal_24: float,
    p72_mode: str,
) -> np.ndarray:
    gbsa_calibrated = _power_calibrate_24h(gbsa_predictions, power_cal_24)
    rsf_component = rsf_predictions if rsf_predictions is not None else np.zeros_like(gbsa_predictions)
    result = np.zeros_like(gbsa_calibrated)

    horizon_to_column = {12: 0, 24: 1, 48: 2}
    for horizon, column_index in horizon_to_column.items():
        zone_key = str(horizon)
        lgb_column_index = 1 if horizon in (12, 24) else 2
        near_weights = blend_weights[zone_key]["near"]
        far_weights = blend_weights[zone_key]["far"]

        near_values = (
            near_weights.get("gbsa", 0.0) * gbsa_calibrated[:, column_index]
            + near_weights.get("cox", 0.0) * cox_predictions[:, column_index]
            + near_weights.get("rsf", 0.0) * rsf_component[:, column_index]
            + near_weights.get("lgb", 0.0) * lgb_near_predictions[:, lgb_column_index]
        )
        far_values = (
            far_weights.get("gbsa", 0.0) * gbsa_calibrated[:, column_index]
            + far_weights.get("cox", 0.0) * cox_predictions[:, column_index]
            + far_weights.get("rsf", 0.0) * rsf_component[:, column_index]
            + far_weights.get("lgb", 0.0) * lgb_far_predictions[:, lgb_column_index]
        )
        result[:, column_index] = np.where(near_mask, near_values, far_values)

    if p72_mode == "constant1":
        result[:, 3] = 1.0
    elif p72_mode == "gbsa":
        result[:, 3] = gbsa_calibrated[:, 3]
    elif p72_mode == "cox":
        result[:, 3] = cox_predictions[:, 3]
    elif p72_mode == "rsf":
        result[:, 3] = rsf_component[:, 3]
    elif p72_mode == "distance_sigmoid":
        result[:, 3] = sigmoid_pred(distance_values, threshold=5450.0, scale=50.0)
    else:
        raise ValueError(f"Unsupported p72_mode: {p72_mode}")

    return enforce_monotonicity(np.clip(result, 0.0, 1.0))


def _simplex_weight_grid(step: float = 0.05) -> list[dict[str, float]]:
    values = np.round(np.arange(0.0, 1.0 + step, step), 10)
    candidates: list[dict[str, float]] = []
    for gbsa_weight in values:
        for cox_weight in values:
            for rsf_weight in values:
                lgb_weight = round(1.0 - gbsa_weight - cox_weight - rsf_weight, 10)
                if lgb_weight < -1e-9 or lgb_weight > 1.0:
                    continue
                candidates.append(
                    {
                        "gbsa": float(gbsa_weight),
                        "cox": float(cox_weight),
                        "rsf": float(rsf_weight),
                        "lgb": float(max(lgb_weight, 0.0)),
                    }
                )
    return candidates


def search_stack_configuration(
    train_df: pd.DataFrame,
    gbsa_predictions: np.ndarray,
    cox_predictions: np.ndarray,
    rsf_predictions: np.ndarray,
    lgb_near_predictions: np.ndarray,
    lgb_far_predictions: np.ndarray,
    blend_weights: dict[str, dict[str, dict[str, float]]],
    power_cal_24: float,
    p72_mode: str,
    lock_near_weights: bool = True,
    search_far_weights: bool = True,
    search_power_cal_24: bool = True,
    search_p72_mode: bool = True,
    verbose: bool = True,
) -> tuple[dict[str, dict[str, dict[str, float]]], float, str, dict[str, float], np.ndarray]:
    near_mask = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < 5000.0
    distance_values = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float)
    best_weights = copy.deepcopy(blend_weights)
    best_power = power_cal_24
    best_p72_mode = p72_mode
    best_oof = build_zone_stacked_predictions(
        gbsa_predictions=gbsa_predictions,
        cox_predictions=cox_predictions,
        rsf_predictions=rsf_predictions,
        lgb_near_predictions=lgb_near_predictions,
        lgb_far_predictions=lgb_far_predictions,
        distance_values=distance_values,
        near_mask=near_mask,
        blend_weights=best_weights,
        power_cal_24=best_power,
        p72_mode=best_p72_mode,
    )
    best_metric = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=best_oof,
    ).to_dict()

    candidate_weights = _simplex_weight_grid(step=0.05)
    search_slots = []
    if not lock_near_weights:
        search_slots.extend([("12", "near"), ("24", "near"), ("48", "near")])
    if search_far_weights:
        search_slots.extend([("24", "far"), ("48", "far")])

    for horizon_key, zone_key in search_slots:
        for weight_candidate in candidate_weights:
            trial_weights = copy.deepcopy(best_weights)
            trial_weights[horizon_key][zone_key] = weight_candidate
            candidate_oof = build_zone_stacked_predictions(
                gbsa_predictions=gbsa_predictions,
                cox_predictions=cox_predictions,
                rsf_predictions=rsf_predictions,
                lgb_near_predictions=lgb_near_predictions,
                lgb_far_predictions=lgb_far_predictions,
                distance_values=distance_values,
                near_mask=near_mask,
                blend_weights=trial_weights,
                power_cal_24=best_power,
                p72_mode=best_p72_mode,
            )
            candidate_metric = compute_metric_report(
                time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
                event_values=train_df["event"].to_numpy(dtype=int),
                prediction_matrix=candidate_oof,
            ).to_dict()
            if candidate_metric["hybrid_score"] > best_metric["hybrid_score"]:
                best_weights = trial_weights
                best_metric = candidate_metric
                best_oof = candidate_oof

    if search_power_cal_24:
        for candidate_power in [1.0, 1.05, 1.1, 1.15]:
            candidate_oof = build_zone_stacked_predictions(
                gbsa_predictions=gbsa_predictions,
                cox_predictions=cox_predictions,
                rsf_predictions=rsf_predictions,
                lgb_near_predictions=lgb_near_predictions,
                lgb_far_predictions=lgb_far_predictions,
                distance_values=distance_values,
                near_mask=near_mask,
                blend_weights=best_weights,
                power_cal_24=candidate_power,
                p72_mode=best_p72_mode,
            )
            candidate_metric = compute_metric_report(
                time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
                event_values=train_df["event"].to_numpy(dtype=int),
                prediction_matrix=candidate_oof,
            ).to_dict()
            if candidate_metric["hybrid_score"] > best_metric["hybrid_score"]:
                best_power = candidate_power
                best_metric = candidate_metric
                best_oof = candidate_oof

    if search_p72_mode:
        for candidate_mode in ["constant1", "gbsa", "cox", "rsf", "distance_sigmoid"]:
            candidate_oof = build_zone_stacked_predictions(
                gbsa_predictions=gbsa_predictions,
                cox_predictions=cox_predictions,
                rsf_predictions=rsf_predictions,
                lgb_near_predictions=lgb_near_predictions,
                lgb_far_predictions=lgb_far_predictions,
                distance_values=distance_values,
                near_mask=near_mask,
                blend_weights=best_weights,
                power_cal_24=best_power,
                p72_mode=candidate_mode,
            )
            candidate_metric = compute_metric_report(
                time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
                event_values=train_df["event"].to_numpy(dtype=int),
                prediction_matrix=candidate_oof,
            ).to_dict()
            if candidate_metric["hybrid_score"] > best_metric["hybrid_score"]:
                best_p72_mode = candidate_mode
                best_metric = candidate_metric
                best_oof = candidate_oof

    if verbose:
        print("Best stacked metric:", best_metric)
        print("Best power/p72:", best_power, best_p72_mode)

    return best_weights, best_power, best_p72_mode, best_metric, best_oof


def run_stacked_survival_pipeline(
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    config: StackedSurvivalConfig | None = None,
    verbose: bool = True,
) -> StackedSurvivalArtifacts:
    stack_config = config or StackedSurvivalConfig()
    train_df, test_df = load_train_test(data_dir)
    features = split_model_frames(
        train_df=train_df,
        test_df=test_df,
        use_engineered_surv_features=False,
        add_stack_features=True,
    )

    event_values = train_df["event"].to_numpy(dtype=int)
    time_values = train_df["time_to_hit_hours"].to_numpy(dtype=float)
    near_train = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < stack_config.strat_threshold
    near_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < stack_config.strat_threshold

    oof_gbsa, test_gbsa = train_gbsa_stack(
        X_train=features.X_surv_train,
        X_test=features.X_surv_test,
        event_values=event_values,
        time_values=time_values,
        config=stack_config,
        verbose=verbose,
    )

    X_cox_train = _select_columns(features.train_processed, stack_config.cox_features)
    X_cox_test = _select_columns(features.test_processed, stack_config.cox_features)
    oof_cox, test_cox = train_cox_stack(
        X_train=X_cox_train,
        X_test=X_cox_test,
        event_values=event_values,
        time_values=time_values,
        config=stack_config,
        verbose=verbose,
    )

    oof_rsf, test_rsf = train_rsf_stack(
        X_train=features.X_surv_train,
        X_test=features.X_surv_test,
        event_values=event_values,
        time_values=time_values,
        config=stack_config,
        verbose=verbose,
    )

    oof_lgb_near, test_lgb_near, oof_lgb_far, test_lgb_far = train_zone_lgb_stack(
        train_processed=features.train_processed,
        test_processed=features.test_processed,
        event_values=event_values,
        time_values=time_values,
        config=stack_config,
        verbose=verbose,
    )

    best_weights = copy.deepcopy(stack_config.blend_weights)
    best_power = stack_config.power_cal_24
    best_p72_mode = stack_config.p72_mode

    if (
        stack_config.search_far_weights
        or stack_config.search_p72_mode
        or stack_config.search_power_cal_24
        or not stack_config.lock_near_weights
    ):
        (
            best_weights,
            best_power,
            best_p72_mode,
            metric_report,
            oof_predictions,
        ) = search_stack_configuration(
            train_df=train_df,
            gbsa_predictions=oof_gbsa,
            cox_predictions=oof_cox,
            rsf_predictions=oof_rsf,
            lgb_near_predictions=oof_lgb_near,
            lgb_far_predictions=oof_lgb_far,
            blend_weights=best_weights,
            power_cal_24=best_power,
            p72_mode=best_p72_mode,
            lock_near_weights=stack_config.lock_near_weights,
            search_far_weights=stack_config.search_far_weights,
            search_power_cal_24=stack_config.search_power_cal_24,
            search_p72_mode=stack_config.search_p72_mode,
            verbose=verbose,
        )
    else:
        oof_predictions = build_zone_stacked_predictions(
            gbsa_predictions=oof_gbsa,
            cox_predictions=oof_cox,
            rsf_predictions=oof_rsf,
            lgb_near_predictions=oof_lgb_near,
            lgb_far_predictions=oof_lgb_far,
            distance_values=train_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
            near_mask=near_train,
            blend_weights=best_weights,
            power_cal_24=best_power,
            p72_mode=best_p72_mode,
        )
        metric_report = compute_metric_report(
            time_values=time_values,
            event_values=event_values,
            prediction_matrix=oof_predictions,
        ).to_dict()

    test_predictions = build_zone_stacked_predictions(
        gbsa_predictions=test_gbsa,
        cox_predictions=test_cox,
        rsf_predictions=test_rsf,
        lgb_near_predictions=test_lgb_near,
        lgb_far_predictions=test_lgb_far,
        distance_values=test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        near_mask=near_test,
        blend_weights=best_weights,
        power_cal_24=best_power,
        p72_mode=best_p72_mode,
    )

    final_config = copy.deepcopy(stack_config)
    final_config.blend_weights = best_weights
    final_config.power_cal_24 = best_power
    final_config.p72_mode = best_p72_mode

    artifacts = StackedSurvivalArtifacts(
        train_df=train_df,
        test_df=test_df,
        features=features,
        config=final_config,
        oof_gbsa=oof_gbsa,
        test_gbsa=test_gbsa,
        oof_cox=oof_cox,
        test_cox=test_cox,
        oof_rsf=oof_rsf,
        test_rsf=test_rsf,
        oof_lgb_near=oof_lgb_near,
        test_lgb_near=test_lgb_near,
        oof_lgb_far=oof_lgb_far,
        test_lgb_far=test_lgb_far,
        oof_predictions=oof_predictions,
        test_predictions=test_predictions,
        metric_report=metric_report,
        blend_weights=best_weights,
    )

    if output_dir is not None:
        save_stacked_survival_artifacts(artifacts, output_dir)

    return artifacts


def save_stacked_survival_artifacts(
    artifacts: StackedSurvivalArtifacts, output_dir: str | Path
) -> None:
    resolved_dir = ensure_directory(output_dir)
    oof_frame = build_submission_frame(
        event_ids=artifacts.train_df["event_id"],
        predictions=artifacts.oof_predictions,
    )
    oof_frame.insert(1, "time_to_hit_hours", artifacts.train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", artifacts.train_df["event"])

    submission = build_submission_frame(
        event_ids=artifacts.test_df["event_id"],
        predictions=artifacts.test_predictions,
    )

    save_dataframe(oof_frame, resolved_dir / "oof_predictions.csv")
    save_dataframe(submission, resolved_dir / "submission.csv")
    save_json(artifacts.metric_report, resolved_dir / "metrics.json")
    save_json(
        {
            **artifacts.config.to_dict(),
            "blend_weights": artifacts.blend_weights,
        },
        resolved_dir / "config.json",
    )
    np.savez_compressed(
        resolved_dir / "predictions.npz",
        oof_predictions=artifacts.oof_predictions,
        test_predictions=artifacts.test_predictions,
        oof_gbsa=artifacts.oof_gbsa,
        test_gbsa=artifacts.test_gbsa,
        oof_cox=artifacts.oof_cox,
        test_cox=artifacts.test_cox,
        oof_rsf=artifacts.oof_rsf,
        test_rsf=artifacts.test_rsf,
        oof_lgb_near=artifacts.oof_lgb_near,
        test_lgb_near=artifacts.test_lgb_near,
        oof_lgb_far=artifacts.oof_lgb_far,
        test_lgb_far=artifacts.test_lgb_far,
    )
