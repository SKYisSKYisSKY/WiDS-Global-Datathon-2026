from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

from src.data import ensure_directory, load_train_test, save_json
from src.features import split_model_frames
from src.metrics import compute_ipcw_weights, make_binary_target
from src.stacked_survival import STACK_FAR_LGB_FEATURES, STACK_NEAR_LGB_FEATURES

ZONE_CATBOOST_NEAR_CONFIGS = {
    24: {
        "depth": 3,
        "learning_rate": 0.05,
        "iterations": 250,
        "l2_leaf_reg": 6.0,
        "random_strength": 0.5,
    },
    48: {
        "depth": 3,
        "learning_rate": 0.04,
        "iterations": 300,
        "l2_leaf_reg": 5.0,
        "random_strength": 0.5,
    },
}

ZONE_CATBOOST_FAR_CONFIGS = {
    24: {
        "depth": 2,
        "learning_rate": 0.04,
        "iterations": 250,
        "l2_leaf_reg": 8.0,
        "random_strength": 0.8,
    },
    48: {
        "depth": 2,
        "learning_rate": 0.04,
        "iterations": 300,
        "l2_leaf_reg": 7.0,
        "random_strength": 0.8,
    },
}

ZONE_CATBOOST_SEEDS_FULL = [123, 456, 789, 777, 666, 1511, 1523, 2025, 2026, 2033]
ZONE_CATBOOST_SEEDS_FAST = [123, 456, 789]


@dataclass
class ZoneCatBoostConfig:
    near_features: list[str] = field(default_factory=lambda: list(STACK_NEAR_LGB_FEATURES))
    far_features: list[str] = field(default_factory=lambda: list(STACK_FAR_LGB_FEATURES))
    near_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(ZONE_CATBOOST_NEAR_CONFIGS)
    )
    far_configs: dict[int, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(ZONE_CATBOOST_FAR_CONFIGS)
    )
    near_seeds: list[int] = field(default_factory=lambda: list(ZONE_CATBOOST_SEEDS_FULL))
    far_seeds: list[int] = field(default_factory=lambda: list(ZONE_CATBOOST_SEEDS_FULL))
    n_splits: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "near_features": self.near_features,
            "far_features": self.far_features,
            "near_configs": self.near_configs,
            "far_configs": self.far_configs,
            "near_seeds": self.near_seeds,
            "far_seeds": self.far_seeds,
            "n_splits": self.n_splits,
        }


def _select_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in frame.columns]
    return frame[available].copy()


def _build_model(config: dict[str, Any], seed: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        verbose=False,
        allow_writing_files=False,
        random_seed=seed,
        **config,
    )


def train_zone_catboost(
    data_dir: str | Path | None = None,
    config: ZoneCatBoostConfig | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    zone_config = config or ZoneCatBoostConfig()
    train_df, test_df = load_train_test(data_dir)
    features = split_model_frames(
        train_df=train_df,
        test_df=test_df,
        add_stack_features=True,
    )
    event_values = train_df["event"].to_numpy(dtype=int)
    time_values = train_df["time_to_hit_hours"].to_numpy(dtype=float)

    near_train = _select_columns(features.train_processed, zone_config.near_features)
    near_test = _select_columns(features.test_processed, zone_config.near_features)
    far_train = _select_columns(features.train_processed, zone_config.far_features)
    far_test = _select_columns(features.test_processed, zone_config.far_features)

    oof_near = np.full((len(train_df), 4), np.nan, dtype=float)
    test_near = np.full((len(test_df), 4), np.nan, dtype=float)
    oof_far = np.full((len(train_df), 4), np.nan, dtype=float)
    test_far = np.full((len(test_df), 4), np.nan, dtype=float)

    zone_specs = [
        ("near", near_train, near_test, zone_config.near_configs, zone_config.near_seeds, oof_near, test_near),
        ("far", far_train, far_test, zone_config.far_configs, zone_config.far_seeds, oof_far, test_far),
    ]

    for horizon in [24, 48]:
        labels, valid_mask = make_binary_target(time_values, event_values, horizon)
        valid_index = np.where(valid_mask)[0]
        column_index = 1 if horizon == 24 else 2

        for zone_name, X_train, X_test, config_map, seeds, oof_matrix, test_matrix in zone_specs:
            all_oof = np.zeros(len(train_df), dtype=float)
            all_test = np.zeros(len(test_df), dtype=float)
            for seed in seeds:
                seed_oof = np.zeros(len(train_df), dtype=float)
                seed_predicted = np.zeros(len(train_df), dtype=bool)
                seed_test = np.zeros(len(test_df), dtype=float)
                cv = StratifiedKFold(
                    n_splits=zone_config.n_splits,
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
                    model = _build_model(config_map[horizon], seed)
                    model.fit(
                        X_train.iloc[train_index],
                        labels[train_index],
                        sample_weight=sample_weight,
                    )
                    seed_oof[fold_valid_index] = model.predict_proba(X_train.iloc[fold_valid_index])[:, 1]
                    seed_predicted[fold_valid_index] = True
                    seed_test += model.predict_proba(X_test)[:, 1] / zone_config.n_splits

                full_weight = compute_ipcw_weights(
                    time_values=time_values[valid_index],
                    event_values=event_values[valid_index],
                    horizon=horizon,
                )
                full_model = _build_model(config_map[horizon], seed)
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

            oof_matrix[:, column_index] = all_oof / float(len(seeds))
            test_matrix[:, column_index] = all_test / float(len(seeds))

            if verbose:
                print(f"CatBoost {zone_name} {horizon}h complete ({len(seeds)} seeds)")

    payload = {
        "oof_near": oof_near,
        "test_near": test_near,
        "oof_far": oof_far,
        "test_far": test_far,
    }

    if output_dir is not None:
        resolved_dir = ensure_directory(output_dir)
        np.savez_compressed(
            resolved_dir / "predictions.npz",
            **payload,
        )
        save_json(zone_config.to_dict(), resolved_dir / "config.json")

    return payload
