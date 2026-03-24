from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZONS_PRED = np.array([12, 24, 48, 72], dtype=float)
TARGET_COLUMNS = ("event_id", "event", "time_to_hit_hours")
ID_COLUMNS = ("event_id",)


@dataclass
class FeatureBundle:
    train_processed: pd.DataFrame
    test_processed: pd.DataFrame
    X_surv_train: pd.DataFrame
    X_surv_test: pd.DataFrame
    X_tree_train: pd.DataFrame
    X_tree_test: pd.DataFrame


def _rank_against_reference(values: np.ndarray, reference_values: np.ndarray) -> np.ndarray:
    if reference_values.size == 0:
        return np.zeros(len(values), dtype=float)
    sorted_reference = np.sort(reference_values.astype(float))
    return np.searchsorted(sorted_reference, values.astype(float), side="left") / float(
        len(sorted_reference)
    )


def create_features(
    df: pd.DataFrame,
    fit_df: pd.DataFrame | None = None,
    add_stack_features: bool = False,
) -> pd.DataFrame:
    result = df.copy()
    dist = result["dist_min_ci_0_5h"].clip(lower=1)
    speed = result["closing_speed_m_per_h"]
    perimeters = result["num_perimeters_0_5h"]
    area_first = result["area_first_ha"]

    result["log_distance"] = np.log1p(dist)
    result["inv_distance"] = 1 / (dist / 1000 + 0.1)
    result["inv_distance_sq"] = result["inv_distance"] ** 2
    result["sqrt_distance"] = np.sqrt(dist)
    result["dist_km"] = dist / 1000
    result["dist_km_sq"] = result["dist_km"] ** 2
    result["dist_rank"] = dist.rank(pct=True)

    fire_radius = np.sqrt(area_first * 10000 / np.pi)
    result["radius_to_dist"] = fire_radius / dist
    result["area_to_dist_ratio"] = area_first / (dist / 1000 + 0.1)
    result["log_area_dist_ratio"] = np.log1p(area_first) - np.log1p(dist)

    if add_stack_features:
        result["fire_radius_km"] = fire_radius / 1000.0

    result["has_movement"] = (perimeters > 1).astype(float)

    closing_pos = speed.clip(lower=0)
    result["eta_hours"] = np.where(closing_pos > 0.01, dist / closing_pos, 9999).clip(
        max=9999
    )
    result["log_eta"] = np.log1p(result["eta_hours"].clip(0, 9999))

    radial_growth = result["radial_growth_rate_m_per_h"].clip(lower=0)
    effective_closing = closing_pos + radial_growth
    result["effective_closing_speed"] = effective_closing
    result["eta_effective"] = np.where(
        effective_closing > 0.01, dist / effective_closing, 9999
    ).clip(max=9999)

    result["threat_score"] = result["alignment_abs"] * speed / np.log1p(dist)
    result["fire_urgency"] = perimeters * speed
    result["growth_intensity"] = result["area_growth_rate_ha_per_h"] * perimeters

    result["zone_critical"] = (dist < 5000).astype(float)
    result["zone_warning"] = ((dist >= 5000) & (dist < 10000)).astype(float)
    result["zone_safe"] = (dist >= 10000).astype(float)

    if add_stack_features:
        result["zone_near"] = (dist < 5000).astype(float)
        result["zone_far"] = (dist >= 5000).astype(float)

    result["is_summer"] = result["event_start_month"].isin([6, 7, 8]).astype(float)
    result["is_afternoon"] = (
        (result["event_start_hour"] >= 12) & (result["event_start_hour"] < 20)
    ).astype(float)

    if add_stack_features:
        reference_frame = fit_df if fit_df is not None else df
        reference_dist = reference_frame["dist_min_ci_0_5h"].clip(lower=1)
        reference_speed = reference_frame["closing_speed_m_per_h"].to_numpy(dtype=float)
        reference_threat = (
            reference_frame["alignment_abs"].to_numpy(dtype=float)
            * reference_speed
            / np.log1p(reference_dist.to_numpy(dtype=float))
        )

        near_reference = reference_speed[reference_dist.to_numpy(dtype=float) < 5000.0]
        far_reference = reference_threat[reference_dist.to_numpy(dtype=float) >= 5000.0]

        near_mask = dist.to_numpy(dtype=float) < 5000.0
        far_mask = ~near_mask
        near_speed_rank = np.zeros(len(result), dtype=float)
        far_threat_rank = np.zeros(len(result), dtype=float)

        if near_mask.any():
            near_speed_rank[near_mask] = _rank_against_reference(
                values=speed.to_numpy(dtype=float)[near_mask],
                reference_values=near_reference,
            )
        if far_mask.any():
            far_threat_rank[far_mask] = _rank_against_reference(
                values=result["threat_score"].to_numpy(dtype=float)[far_mask],
                reference_values=far_reference,
            )

        result["near_speed_rank"] = near_speed_rank
        result["far_threat_rank"] = far_threat_rank

    drop_cols = [
        "relative_growth_0_5h",
        "projected_advance_m",
        "centroid_displacement_m",
        "centroid_speed_m_per_h",
        "closing_speed_abs_m_per_h",
        "area_growth_abs_0_5h",
    ]
    result = result.drop(columns=[col for col in drop_cols if col in result.columns])
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0)
    return result


def split_model_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_engineered_surv_features: bool = False,
    add_stack_features: bool = False,
) -> FeatureBundle:
    train_processed = create_features(
        train_df,
        fit_df=train_df,
        add_stack_features=add_stack_features,
    )
    test_processed = create_features(
        test_df,
        fit_df=train_df,
        add_stack_features=add_stack_features,
    )

    surv_train_source = train_processed if use_engineered_surv_features else train_df
    surv_test_source = test_processed if use_engineered_surv_features else test_df

    X_surv_train = surv_train_source.drop(columns=list(TARGET_COLUMNS))
    X_surv_test = surv_test_source.drop(columns=list(ID_COLUMNS))
    X_tree_train = train_processed.drop(columns=list(TARGET_COLUMNS))
    X_tree_test = test_processed.drop(columns=list(ID_COLUMNS))

    return FeatureBundle(
        train_processed=train_processed,
        test_processed=test_processed,
        X_surv_train=X_surv_train,
        X_surv_test=X_surv_test,
        X_tree_train=X_tree_train,
        X_tree_test=X_tree_test,
    )
