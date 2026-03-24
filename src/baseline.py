from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.util import Surv

from src.data import build_submission_frame, ensure_directory, load_train_test, save_dataframe, save_json
from src.features import FeatureBundle, split_model_frames
from src.metrics import compute_ipcw_weights, compute_metric_report, make_binary_target
from src.postprocess import BlendConfig, blend_baseline_predictions

DEFAULT_GBSA_CONFIGS = [
    {
        "learning_rate": 0.01,
        "subsample": 0.7,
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
        "subsample": 0.6,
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
]

DEFAULT_LGB_CONFIGS = {
    24: {
        "max_depth": 3,
        "learning_rate": 0.03,
        "n_estimators": 300,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "min_child_samples": 8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "num_leaves": 7,
    },
    48: {
        "max_depth": 2,
        "learning_rate": 0.05,
        "n_estimators": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "num_leaves": 4,
    },
}

DEFAULT_LGB_SEEDS = [
    31,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    70,
    77,
    123,
    239,
    279,
    456,
    666,
    777,
    789,
    1511,
    1523,
    1984,
    1991,
    2024,
    2025,
    2026,
    2033,
    2034,
    2035,
    2036,
    2077,
    3077,
    123456,
    654321,
]


@dataclass
class BaselineConfig:
    blend_config: BlendConfig = field(default_factory=BlendConfig)
    gbsa_configs: list[dict[str, Any]] = field(default_factory=lambda: list(DEFAULT_GBSA_CONFIGS))
    gbsa_seeds: list[int] = field(default_factory=lambda: list(range(42, 52)))
    lgb_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: {horizon: dict(config) for horizon, config in DEFAULT_LGB_CONFIGS.items()}
    )
    lgb_seeds: list[int] = field(default_factory=lambda: list(DEFAULT_LGB_SEEDS))
    n_splits: int = 5
    use_engineered_surv_features: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "blend_config": self.blend_config.to_dict(),
            "gbsa_configs": self.gbsa_configs,
            "gbsa_seeds": self.gbsa_seeds,
            "lgb_configs": self.lgb_configs,
            "lgb_seeds": self.lgb_seeds,
            "n_splits": self.n_splits,
            "use_engineered_surv_features": self.use_engineered_surv_features,
        }


@dataclass
class BaselineArtifacts:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    features: FeatureBundle
    config: BaselineConfig
    oof_gbsa: np.ndarray
    test_gbsa: np.ndarray
    oof_lgb: dict[int, np.ndarray]
    test_lgb: dict[int, np.ndarray]
    oof_lgb_matrix: np.ndarray
    test_lgb_matrix: np.ndarray
    oof_final: np.ndarray
    test_final: np.ndarray
    metric_report: dict[str, float]


def get_surv_predictions(model: GradientBoostingSurvivalAnalysis, frame: pd.DataFrame) -> np.ndarray:
    horizons = np.array([12, 24, 48, 72], dtype=float)
    survival_functions = model.predict_survival_function(frame)
    predictions = np.empty((len(survival_functions), len(horizons)), dtype=float)
    for row_index, survival_function in enumerate(survival_functions):
        time_min, time_max = survival_function.domain
        predictions[row_index, :] = survival_function(np.clip(horizons, time_min, time_max))
    return 1.0 - predictions


def train_gbsa_cv_bag(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: BaselineConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_surv = Surv.from_arrays(event=event_values.astype(bool), time=time_values.astype(float))
    n_train = len(X_train)
    n_test = len(X_test)
    oof_sum = np.zeros((n_train, 4), dtype=float)
    oof_count = np.zeros(n_train, dtype=float)
    test_sum = np.zeros((n_test, 4), dtype=float)

    total_models = len(config.gbsa_configs) * len(config.gbsa_seeds) * config.n_splits
    model_count = 0
    start = perf_counter()

    for cfg_index, gbsa_config in enumerate(config.gbsa_configs, start=1):
        for seed in config.gbsa_seeds:
            cv = StratifiedKFold(
                n_splits=config.n_splits,
                shuffle=True,
                random_state=seed,
            )
            for train_index, valid_index in cv.split(X_train, event_values):
                model = GradientBoostingSurvivalAnalysis(
                    **{**gbsa_config, "random_state": seed}
                )
                model.fit(X_train.iloc[train_index], y_surv[train_index])
                oof_sum[valid_index] += get_surv_predictions(model, X_train.iloc[valid_index])
                oof_count[valid_index] += 1
                test_sum += get_surv_predictions(model, X_test)
                model_count += 1

        if verbose:
            elapsed_minutes = (perf_counter() - start) / 60.0
            print(
                f"GBSA config {cfg_index}/{len(config.gbsa_configs)} complete "
                f"[{model_count}/{total_models}, {elapsed_minutes:.1f}m]"
            )

    oof_predictions = oof_sum / np.clip(oof_count[:, None], 1.0, None)
    test_predictions = test_sum / float(total_models)
    return oof_predictions, test_predictions


def train_lgb_ipcw_cv_bag(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event_values: np.ndarray,
    time_values: np.ndarray,
    config: BaselineConfig,
    verbose: bool = True,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    n_train = len(X_train)
    n_test = len(X_test)
    oof_predictions: dict[int, np.ndarray] = {}
    test_predictions: dict[int, np.ndarray] = {}

    for horizon, lgb_config in config.lgb_configs.items():
        labels, valid_mask = make_binary_target(time_values, event_values, horizon)
        valid_index = np.where(valid_mask)[0]
        horizon_oof_sum = np.zeros(n_train, dtype=float)
        horizon_oof_count = np.zeros(n_train, dtype=float)
        horizon_test_sum = np.zeros(n_test, dtype=float)

        for seed in config.lgb_seeds:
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
                    **lgb_config,
                    objective="binary",
                    random_state=seed,
                    verbose=-1,
                )
                model.fit(
                    X_train.iloc[train_index],
                    labels[train_index],
                    sample_weight=sample_weight,
                )
                horizon_oof_sum[fold_valid_index] += model.predict_proba(
                    X_train.iloc[fold_valid_index]
                )[:, 1]
                horizon_oof_count[fold_valid_index] += 1
                horizon_test_sum += model.predict_proba(X_test)[:, 1]

        full_oof = np.full(n_train, np.nan, dtype=float)
        valid_counts = np.clip(horizon_oof_count[valid_index], 1.0, None)
        full_oof[valid_index] = horizon_oof_sum[valid_index] / valid_counts
        oof_predictions[horizon] = full_oof
        test_predictions[horizon] = horizon_test_sum / float(
            len(config.lgb_seeds) * config.n_splits
        )

        if verbose:
            print(
                f"LGB {horizon}h complete ({len(config.lgb_seeds)} seeds, "
                f"{valid_index.size} valid rows)"
            )

    return oof_predictions, test_predictions


def pack_lgb_predictions(
    prediction_by_horizon: dict[int, np.ndarray], row_count: int
) -> np.ndarray:
    packed = np.full((row_count, 4), np.nan, dtype=float)
    if 24 in prediction_by_horizon:
        packed[:, 1] = prediction_by_horizon[24]
    if 48 in prediction_by_horizon:
        packed[:, 2] = prediction_by_horizon[48]
    return packed


def run_public_baseline(
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    config: BaselineConfig | None = None,
    verbose: bool = True,
) -> BaselineArtifacts:
    baseline_config = config or BaselineConfig()
    train_df, test_df = load_train_test(data_dir)
    features = split_model_frames(
        train_df=train_df,
        test_df=test_df,
        use_engineered_surv_features=baseline_config.use_engineered_surv_features,
    )

    event_values = train_df["event"].to_numpy(dtype=int)
    time_values = train_df["time_to_hit_hours"].to_numpy(dtype=float)

    oof_gbsa, test_gbsa = train_gbsa_cv_bag(
        X_train=features.X_surv_train,
        X_test=features.X_surv_test,
        event_values=event_values,
        time_values=time_values,
        config=baseline_config,
        verbose=verbose,
    )
    oof_lgb, test_lgb = train_lgb_ipcw_cv_bag(
        X_train=features.X_tree_train,
        X_test=features.X_tree_test,
        event_values=event_values,
        time_values=time_values,
        config=baseline_config,
        verbose=verbose,
    )

    oof_lgb_matrix = pack_lgb_predictions(oof_lgb, len(train_df))
    test_lgb_matrix = pack_lgb_predictions(test_lgb, len(test_df))

    oof_final = blend_baseline_predictions(
        gbsa_predictions=oof_gbsa,
        lgb_prediction_matrix=oof_lgb_matrix,
        distance_values=train_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=baseline_config.blend_config,
    )
    test_final = blend_baseline_predictions(
        gbsa_predictions=test_gbsa,
        lgb_prediction_matrix=test_lgb_matrix,
        distance_values=test_df["dist_min_ci_0_5h"].to_numpy(dtype=float),
        config=baseline_config.blend_config,
    )

    metric_report = compute_metric_report(
        time_values=time_values,
        event_values=event_values,
        prediction_matrix=oof_final,
    ).to_dict()

    artifacts = BaselineArtifacts(
        train_df=train_df,
        test_df=test_df,
        features=features,
        config=baseline_config,
        oof_gbsa=oof_gbsa,
        test_gbsa=test_gbsa,
        oof_lgb=oof_lgb,
        test_lgb=test_lgb,
        oof_lgb_matrix=oof_lgb_matrix,
        test_lgb_matrix=test_lgb_matrix,
        oof_final=oof_final,
        test_final=test_final,
        metric_report=metric_report,
    )

    if output_dir is not None:
        save_baseline_artifacts(artifacts=artifacts, output_dir=output_dir)

    return artifacts


def save_baseline_artifacts(artifacts: BaselineArtifacts, output_dir: str | Path) -> None:
    resolved_dir = ensure_directory(output_dir)

    train_oof = build_submission_frame(
        event_ids=artifacts.train_df["event_id"],
        predictions=artifacts.oof_final,
    )
    train_oof.insert(1, "time_to_hit_hours", artifacts.train_df["time_to_hit_hours"])
    train_oof.insert(2, "event", artifacts.train_df["event"])

    submission = build_submission_frame(
        event_ids=artifacts.test_df["event_id"],
        predictions=artifacts.test_final,
    )

    save_dataframe(train_oof, resolved_dir / "oof_predictions.csv")
    save_dataframe(submission, resolved_dir / "submission.csv")
    save_json(artifacts.metric_report, resolved_dir / "metrics.json")
    save_json(artifacts.config.to_dict(), resolved_dir / "config.json")

    np.savez_compressed(
        resolved_dir / "predictions.npz",
        oof_gbsa=artifacts.oof_gbsa,
        test_gbsa=artifacts.test_gbsa,
        oof_lgb_24=artifacts.oof_lgb.get(24),
        test_lgb_24=artifacts.test_lgb.get(24),
        oof_lgb_48=artifacts.oof_lgb.get(48),
        test_lgb_48=artifacts.test_lgb.get(48),
        oof_final=artifacts.oof_final,
        test_final=artifacts.test_final,
    )
