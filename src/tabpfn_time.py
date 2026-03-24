from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier

from src.data import ensure_directory, load_train_test, save_json
from src.features import create_features
from src.metrics import compute_metric_report
from src.postprocess import enforce_monotonicity

TABPFN_TIME_FEATURES = [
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

TABPFN_TIME_DEFAULT_SEEDS = [42]
TABPFN_TIME_ROBUST_SEEDS = [42, 43, 44]


@dataclass
class TabPFNTimeConfig:
    features: list[str] = field(default_factory=lambda: list(TABPFN_TIME_FEATURES))
    fit_threshold_m: float = 5000.0
    n_estimators: int = 24
    seeds: list[int] = field(default_factory=lambda: list(TABPFN_TIME_DEFAULT_SEEDS))
    n_splits: int = 3
    device: str = "cuda"
    fit_mode: str = "fit_preprocessors"
    p72_value: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.features,
            "fit_threshold_m": self.fit_threshold_m,
            "n_estimators": self.n_estimators,
            "seeds": self.seeds,
            "n_splits": self.n_splits,
            "device": self.device,
            "fit_mode": self.fit_mode,
            "p72_value": self.p72_value,
        }


def _select_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in frame.columns]
    return frame[available].copy()


def _build_time_bucket_labels(time_values: np.ndarray) -> np.ndarray:
    return np.select(
        [time_values <= 12.0, time_values <= 24.0, time_values <= 48.0],
        [0, 1, 2],
        default=3,
    ).astype(int)


def _build_classifier(config: TabPFNTimeConfig, seed: int) -> TabPFNClassifier:
    return TabPFNClassifier(
        device=config.device,
        n_estimators=config.n_estimators,
        random_state=seed,
        fit_mode=config.fit_mode,
    )


def _to_cumulative_probabilities(
    train_size: int,
    fit_mask: np.ndarray,
    multiclass_probabilities: np.ndarray,
    p72_value: float,
) -> np.ndarray:
    prediction_matrix = np.zeros((train_size, 4), dtype=float)
    prediction_matrix[fit_mask, 0] = multiclass_probabilities[:, 0]
    prediction_matrix[fit_mask, 1] = multiclass_probabilities[:, 0] + multiclass_probabilities[:, 1]
    prediction_matrix[fit_mask, 2] = (
        multiclass_probabilities[:, 0]
        + multiclass_probabilities[:, 1]
        + multiclass_probabilities[:, 2]
    )
    prediction_matrix[:, 3] = p72_value
    return enforce_monotonicity(prediction_matrix)


def train_tabpfn_time_pipeline(
    data_dir: str | Path | None = None,
    config: TabPFNTimeConfig | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    tabpfn_config = config or TabPFNTimeConfig()
    train_df, test_df = load_train_test(data_dir)
    train_features = create_features(train_df, fit_df=train_df, add_stack_features=True)
    test_features = create_features(test_df, fit_df=train_df, add_stack_features=True)
    train_matrix = _select_features(train_features, tabpfn_config.features)
    test_matrix = _select_features(test_features, tabpfn_config.features)

    fit_mask_train = train_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < tabpfn_config.fit_threshold_m
    fit_mask_test = test_df["dist_min_ci_0_5h"].to_numpy(dtype=float) < tabpfn_config.fit_threshold_m
    X_fit = train_matrix.loc[fit_mask_train].to_numpy(dtype=float)
    X_test = test_matrix.loc[fit_mask_test].to_numpy(dtype=float)
    y_fit = _build_time_bucket_labels(
        train_df.loc[fit_mask_train, "time_to_hit_hours"].to_numpy(dtype=float)
    )

    oof_multiclass = np.zeros((len(X_fit), 4), dtype=float)
    test_multiclass = np.zeros((len(X_test), 4), dtype=float)

    for seed in tabpfn_config.seeds:
        seed_oof = np.zeros_like(oof_multiclass)
        cv = StratifiedKFold(
            n_splits=tabpfn_config.n_splits,
            shuffle=True,
            random_state=seed,
        )
        for train_fold, valid_fold in cv.split(X_fit, y_fit):
            model = _build_classifier(tabpfn_config, seed)
            model.fit(X_fit[train_fold], y_fit[train_fold])
            fold_probabilities = model.predict_proba(X_fit[valid_fold])
            seed_oof[valid_fold, : fold_probabilities.shape[1]] = fold_probabilities

        full_model = _build_classifier(tabpfn_config, seed)
        full_model.fit(X_fit, y_fit)
        full_probabilities = full_model.predict_proba(X_test)
        test_multiclass[:, : full_probabilities.shape[1]] += full_probabilities / float(
            len(tabpfn_config.seeds)
        )
        oof_multiclass += seed_oof / float(len(tabpfn_config.seeds))
        if verbose:
            print(f"TabPFN seed {seed} complete")

    oof_predictions = _to_cumulative_probabilities(
        train_size=len(train_df),
        fit_mask=fit_mask_train,
        multiclass_probabilities=oof_multiclass,
        p72_value=tabpfn_config.p72_value,
    )
    test_predictions = _to_cumulative_probabilities(
        train_size=len(test_df),
        fit_mask=fit_mask_test,
        multiclass_probabilities=test_multiclass,
        p72_value=tabpfn_config.p72_value,
    )

    metric_report = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=oof_predictions,
    )
    if verbose:
        print("TabPFN metric:", metric_report.to_dict())

    payload = {
        "oof_predictions": oof_predictions,
        "test_predictions": test_predictions,
        "oof_multiclass": oof_multiclass,
        "test_multiclass": test_multiclass,
        "fit_mask_train": fit_mask_train,
        "fit_mask_test": fit_mask_test,
    }

    if output_dir is not None:
        resolved_dir = ensure_directory(output_dir)
        np.savez_compressed(resolved_dir / "predictions.npz", **payload)
        save_json(
            {
                "config": tabpfn_config.to_dict(),
                "metric_report": metric_report.to_dict(),
            },
            resolved_dir / "config.json",
        )

    return payload
