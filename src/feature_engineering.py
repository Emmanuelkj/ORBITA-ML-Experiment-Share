"""
Causal feature engineering for the ORBITA synthetic transport dataset.

All features at time t are computed strictly from observations at times <= t
(no future-looking calculations), preventing data leakage during model training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def engineer_features_for_journey(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute causal engineered features for a single journey's sorted sensor DataFrame.
    Returns a DataFrame aligned with sensor_df containing only engineered feature columns.
    """
    t1 = sensor_df["temperature_internal_1"].to_numpy(dtype=float)
    t2 = sensor_df["temperature_internal_2"].to_numpy(dtype=float)

    with np.errstate(invalid="ignore"):
        raw_mean = np.nanmean(np.vstack([t1, t2]), axis=0)

    # Causal forward-fill only (no bfill) for temperature trajectory features
    t_mean_series = pd.Series(raw_mean).ffill()
    if pd.isna(t_mean_series.iloc[0]):
        t_mean_series = t_mean_series.fillna(config.TARGET_TEMP_NOMINAL_C)
    t_mean = t_mean_series.to_numpy(dtype=float)

    # Sensor disagreement (NaN if either sensor is missing)
    with np.errstate(invalid="ignore"):
        temp_sensor_diff = np.abs(t1 - t2)

    # Instantaneous rate of change (C / min)
    temp_roc = t_mean_series.diff().fillna(0.0).to_numpy(dtype=float)

    # 15-minute causal rolling statistics
    roll_15 = t_mean_series.rolling(window=15, min_periods=1)
    temp_roll_mean_15m = roll_15.mean().to_numpy(dtype=float)
    temp_roll_max_15m = roll_15.max().to_numpy(dtype=float)
    temp_roll_std_15m = roll_15.std(ddof=0).fillna(0.0).to_numpy(dtype=float)

    # Cumulative thermal excursion and degree-hours (above 4C and below 0C)
    above_4 = np.maximum(0.0, t_mean - config.TARGET_TEMP_MAX_C)
    below_0 = np.maximum(0.0, config.TARGET_TEMP_MIN_C - t_mean)
    in_excursion = ((above_4 > 0.0) | (below_0 > 0.0)).astype(int)

    cum_excursion_min = np.cumsum(in_excursion)
    cum_exp_above_4_dh = np.cumsum(above_4 / 60.0)
    cum_exp_below_0_dh = np.cumsum(below_0 / 60.0)

    # Vectorized consecutive excursion minutes
    c = np.cumsum(in_excursion)
    last_zero = np.maximum.accumulate(np.where(in_excursion == 0, c, 0))
    consecutive_excursion_min = c - last_zero

    # Cooling uptime
    cooling_active = sensor_df["cooling_status"].isin(["ON", "DEGRADED"]).astype(int).to_numpy()
    cooling_uptime_min = np.cumsum(cooling_active)
    elapsed_1_based = np.maximum(1.0, sensor_df["elapsed_minutes"].to_numpy(dtype=float) + 1.0)
    cooling_uptime_ratio = cooling_uptime_min / elapsed_1_based

    # Lid-open cumulative duration
    lid_open_cum_sec = np.cumsum(sensor_df["lid_open_duration_sec"].to_numpy(dtype=float))

    # Shock event count & rolling vibration RMS
    shock = sensor_df["shock_peak_g"].to_numpy(dtype=float)
    shock_events = (shock >= config.ANOMALY_THRESHOLDS.shock_excessive_g).astype(int)
    shock_event_count = np.cumsum(shock_events)

    vib_roll_15m = (
        pd.Series(sensor_df["vibration_rms_g"].to_numpy(dtype=float))
        .rolling(window=15, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )

    # Mobility features
    speed = sensor_df["speed_kmh"].to_numpy(dtype=float)
    stop = sensor_df["stop_event"].to_numpy(dtype=int)
    dist_step_km = np.where(stop == 1, 0.0, np.nan_to_num(speed, nan=0.0) / 60.0)
    # First minute starts at 0 distance travelled
    dist_step_km[0] = 0.0
    distance_travelled_km = np.cumsum(dist_step_km)
    avg_speed_kmh = pd.Series(speed).expanding(min_periods=1).mean().to_numpy(dtype=float)
    stopped_duration_min = np.cumsum(stop)

    # Battery drop rate (% per hour over causal 15-min lookback)
    batt = pd.Series(sensor_df["battery_percentage"].to_numpy(dtype=float))
    batt_diff_15 = (batt.shift(15) - batt)
    # For early rows (<15 min), compute rate from t=0
    early_mask = np.arange(len(batt)) < 15
    elapsed_arr = sensor_df["elapsed_minutes"].to_numpy(dtype=float)
    drop_rate_hr = np.zeros(len(batt), dtype=float)
    non_early = ~early_mask
    drop_rate_hr[non_early] = (batt_diff_15.to_numpy(dtype=float)[non_early] / 15.0) * 60.0
    valid_early = early_mask & (elapsed_arr > 0)
    drop_rate_hr[valid_early] = (
        (batt.iloc[0] - batt.to_numpy(dtype=float)[valid_early]) / elapsed_arr[valid_early]
    ) * 60.0
    drop_rate_hr = np.clip(drop_rate_hr, 0.0, 100.0)

    return pd.DataFrame(
        {
            "temp_internal_mean": np.round(raw_mean, 3),
            "temp_sensor_diff": np.round(temp_sensor_diff, 3),
            "temp_rate_of_change_c_per_min": np.round(temp_roc, 4),
            "temp_rolling_mean_15m": np.round(temp_roll_mean_15m, 3),
            "temp_rolling_max_15m": np.round(temp_roll_max_15m, 3),
            "temp_rolling_std_15m": np.round(temp_roll_std_15m, 4),
            "cumulative_excursion_minutes": cum_excursion_min.astype(int),
            "cumulative_exposure_above_4c_deg_hours": np.round(cum_exp_above_4_dh, 4),
            "cumulative_exposure_below_0c_deg_hours": np.round(cum_exp_below_0_dh, 4),
            "consecutive_excursion_minutes": consecutive_excursion_min.astype(int),
            "cooling_uptime_minutes": cooling_uptime_min.astype(int),
            "cooling_uptime_ratio": np.round(cooling_uptime_ratio, 4),
            "lid_open_cumulative_sec": lid_open_cum_sec.astype(int),
            "shock_event_count": shock_event_count.astype(int),
            "vibration_rms_rolling_mean_15m": np.round(vib_roll_15m, 4),
            "distance_travelled_km": np.round(distance_travelled_km, 3),
            "avg_speed_kmh": np.round(avg_speed_kmh, 2),
            "stopped_duration_minutes": stopped_duration_min.astype(int),
            "battery_drop_rate_pct_per_hr": np.round(drop_rate_hr, 3),
        },
        index=sensor_df.index,
    )


def build_engineered_features(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal engineered features across all journeys in sensor_df."""
    parts = [
        engineer_features_for_journey(group.sort_values("elapsed_minutes"))
        for _, group in sensor_df.groupby("transport_id", sort=False)
    ]
    features_df = pd.concat(parts).sort_index()
    return features_df
