"""
Rule-based Transport Risk Index (TRI) and synthetic anomaly labeling engine.

Engineering Disclaimer:
    TRI, Preservation Risk, and System Risk are synthetic engineering scores
    designed for system-monitoring demonstration. They are NOT clinically
    validated organ viability metrics or transplant suitability assessments.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

import config


def classify_tri(tri_values: np.ndarray) -> np.ndarray:
    """Map numeric TRI (0-100) to Low / Moderate / High / Critical categories."""
    cfg = config.TRI_CONFIG
    conditions = [
        tri_values <= cfg.low_max,
        (tri_values > cfg.low_max) & (tri_values <= cfg.moderate_max),
        (tri_values > cfg.moderate_max) & (tri_values <= cfg.high_max),
        tri_values > cfg.high_max,
    ]
    choices = ["Low", "Moderate", "High", "Critical"]
    return np.select(conditions, choices, default="Critical")


def _effective_internal_temp(df: pd.DataFrame) -> np.ndarray:
    """
    Compute robust internal temperature estimate from dual sensors,
    gracefully handling NaN readings caused by sensor faults.
    """
    t1 = df["temperature_internal_1"].to_numpy(dtype=float)
    t2 = df["temperature_internal_2"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        mean_t = np.nanmean(np.vstack([t1, t2]), axis=0)
    # Forward-fill any rare double-NaN within the series using pandas
    s = pd.Series(mean_t)
    s = s.ffill().bfill().fillna(config.TARGET_TEMP_NOMINAL_C)
    return s.to_numpy(dtype=float)


def compute_risk_labels_for_journey(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Preservation Risk, System Risk, TRI, risk_level, and anomaly labels
    for a single journey's sorted sensor DataFrame.

    Strictly separates preservation risk (thermal / cold-ischemic exposure / cooling)
    from system reliability risk (shock / vibration / lid / battery / sensor faults).
    """
    cfg = config.TRI_CONFIG
    ath = config.ANOMALY_THRESHOLDS
    n = len(sensor_df)

    organ = str(sensor_df["organ_type"].iloc[0])
    ref_hours = config.ORGAN_CONFIGS[organ].reference_duration_hours
    ref_min = ref_hours * 60.0

    elapsed = sensor_df["elapsed_minutes"].to_numpy(dtype=float)
    t_eff = _effective_internal_temp(sensor_df)

    # ------------------------------------------------------------------
    # 1. Thermal excursion & cumulative degree-hours outside 0-4C
    # ------------------------------------------------------------------
    excursion_above = np.maximum(0.0, t_eff - config.TARGET_TEMP_MAX_C)
    excursion_below = np.maximum(0.0, config.TARGET_TEMP_MIN_C - t_eff)
    instant_dev = excursion_above + excursion_below
    in_excursion = (instant_dev > 0.0).astype(int)

    excursion_minutes = np.cumsum(in_excursion)
    cum_deg_hours = np.cumsum(instant_dev / 60.0)

    # ------------------------------------------------------------------
    # 2. Preservation Risk (0-100)
    #    40% Temperature exposure
    #    25% Cold ischemic time (elapsed vs organ reference duration)
    #    15% Temperature trend/history
    #    20% Cooling performance
    # ------------------------------------------------------------------
    # Temperature exposure: blend cumulative degree-hours (60%) + instant excursion (40%)
    cum_score = np.clip((cum_deg_hours / cfg.max_deg_hours_ref) * 100.0, 0.0, 100.0)
    inst_score = np.clip((instant_dev / cfg.max_instant_dev_c_ref) * 100.0, 0.0, 100.0)
    temp_exposure_score = 0.60 * cum_score + 0.40 * inst_score

    # Cold ischemic time relative to organ reference window
    cit_ratio = elapsed / max(1.0, ref_min)
    # Non-linear ramp: low risk early, accelerates past 80% and saturates past 125%
    cit_score = np.clip(
        np.where(cit_ratio <= 0.80, cit_ratio * 50.0, 40.0 + (cit_ratio - 0.80) * 133.33),
        0.0,
        100.0,
    )

    # Temperature trend/history: 15-min rolling slope & recent excursion ratio
    t_series = pd.Series(t_eff)
    slope_15m = t_series.diff(5).fillna(0.0).to_numpy(dtype=float) / 5.0
    # Penalize warming when already >= 3.0C, or cooling down below 0.5C
    unfavorable_slope = np.where(
        t_eff >= 3.0,
        np.maximum(0.0, slope_15m),
        np.where(t_eff <= 0.5, np.maximum(0.0, -slope_15m), 0.0),
    )
    slope_score = np.clip((unfavorable_slope / cfg.max_slope_c_per_min_ref) * 100.0, 0.0, 100.0)
    recent_excursion_ratio = (
        pd.Series(in_excursion).rolling(window=15, min_periods=1).mean().to_numpy(dtype=float)
    )
    trend_score = np.clip(0.55 * slope_score + 0.45 * (recent_excursion_ratio * 100.0), 0.0, 100.0)

    # Cooling performance: degraded or unavailable when thermal demand exists
    c_status = sensor_df["cooling_status"].to_numpy()
    needs_cooling = (t_eff > 3.2).astype(float)
    cooling_penalty = np.zeros(n, dtype=float)
    cooling_penalty = np.where(c_status == "DEGRADED", 55.0 + 30.0 * needs_cooling, cooling_penalty)
    cooling_penalty = np.where(c_status == "UNAVAILABLE", 70.0 + 30.0 * needs_cooling, cooling_penalty)
    cooling_penalty = np.where((c_status == "OFF") & (t_eff > 4.0), 65.0, cooling_penalty)
    cooling_perf_score = np.clip(
        pd.Series(cooling_penalty).rolling(window=10, min_periods=1).mean().to_numpy(dtype=float),
        0.0,
        100.0,
    )

    preservation_risk = np.clip(
        cfg.pres_temp_exposure_weight * temp_exposure_score
        + cfg.pres_cit_weight * cit_score
        + cfg.pres_temp_trend_weight * trend_score
        + cfg.pres_cooling_perf_weight * cooling_perf_score,
        0.0,
        100.0,
    )

    # ------------------------------------------------------------------
    # 3. System Risk (0-100)
    #    30% Shock
    #    20% Vibration
    #    20% Lid opening
    #    20% Battery
    #    10% Sensor reliability
    # ------------------------------------------------------------------
    shock = sensor_df["shock_peak_g"].to_numpy(dtype=float)
    vib = sensor_df["vibration_rms_g"].to_numpy(dtype=float)
    lid_open = sensor_df["lid_open"].to_numpy(dtype=float)
    lid_sec_cum = np.cumsum(sensor_df["lid_open_duration_sec"].to_numpy(dtype=float))
    battery = sensor_df["battery_percentage"].to_numpy(dtype=float)
    sensor_fault = sensor_df["sensor_fault"].to_numpy(dtype=float)

    # Rolling 10-min peak shock + instantaneous shock
    shock_roll = pd.Series(shock).rolling(window=10, min_periods=1).max().to_numpy(dtype=float)
    shock_score = np.clip(((0.6 * shock + 0.4 * shock_roll) / cfg.max_shock_g_ref) * 100.0, 0.0, 100.0)

    vib_roll = pd.Series(vib).rolling(window=10, min_periods=1).mean().to_numpy(dtype=float)
    vib_score = np.clip(((0.5 * vib + 0.5 * vib_roll) / cfg.max_vibration_g_ref) * 100.0, 0.0, 100.0)

    lid_score = np.clip(
        lid_open * 75.0 + np.clip((lid_sec_cum / cfg.max_lid_open_cum_sec_ref) * 50.0, 0.0, 50.0),
        0.0,
        100.0,
    )

    # Battery risk ramps up sharply below 30%
    battery_score = np.clip(
        np.where(
            battery >= 30.0,
            (100.0 - battery) * 0.25,
            17.5 + (30.0 - battery) * 2.75,
        ),
        0.0,
        100.0,
    )

    # Sensor reliability reflects active sensor faults, GPS loss, or network loss
    gps_lost = (sensor_df["gps_status"].to_numpy() == "LOST").astype(float)
    net_lost = (sensor_df["network_status"].to_numpy() == "OFFLINE").astype(float)
    sensor_rel_score = np.clip(
        sensor_fault * 70.0 + gps_lost * 25.0 + net_lost * 20.0,
        0.0,
        100.0,
    )

    system_risk = np.clip(
        cfg.sys_shock_weight * shock_score
        + cfg.sys_vibration_weight * vib_score
        + cfg.sys_lid_weight * lid_score
        + cfg.sys_battery_weight * battery_score
        + cfg.sys_sensor_reliability_weight * sensor_rel_score,
        0.0,
        100.0,
    )

    # ------------------------------------------------------------------
    # 4. Final TRI & Risk Level (round before classifying for exact consistency)
    # ------------------------------------------------------------------
    preservation_risk = np.round(preservation_risk, 2)
    system_risk = np.round(system_risk, 2)
    tri = np.round(
        np.clip(
            cfg.preservation_weight * preservation_risk + cfg.system_weight * system_risk,
            0.0,
            100.0,
        ),
        2,
    )
    risk_level = classify_tri(tri)

    # ------------------------------------------------------------------
    # 5. Event-driven Anomaly Labels (only when actual condition is active)
    # ------------------------------------------------------------------
    cond_temp_exc = t_eff > ath.temp_high_c
    cond_overcool = t_eff < ath.temp_low_c
    cond_shock = shock >= ath.shock_excessive_g
    cond_vib = vib >= ath.vibration_excessive_g
    cond_lid = lid_open == 1
    cond_batt = battery <= ath.low_battery_pct
    cond_sensor = sensor_fault == 1
    cond_gps = gps_lost == 1
    cond_net = net_lost == 1
    cond_stop = sensor_df["stop_event"].to_numpy() == 1

    flag_matrix = np.column_stack(
        [
            cond_temp_exc,
            cond_overcool,
            cond_shock,
            cond_vib,
            cond_lid,
            cond_batt,
            cond_sensor,
            cond_gps,
            cond_net,
            cond_stop,
        ]
    )
    flag_names = [
        "Temperature excursion",
        "Overcooling",
        "Excessive shock",
        "Excessive vibration",
        "Lid opening",
        "Low battery",
        "Sensor malfunction",
        "GPS loss",
        "Network loss",
        "Unexpected stop",
    ]
    active_count = flag_matrix.sum(axis=1)
    anomaly_label = (active_count > 0).astype(int)

    anomaly_type: List[str] = ["None"] * n
    for i in range(n):
        c = int(active_count[i])
        if c == 1:
            idx_true = int(np.argmax(flag_matrix[i]))
            anomaly_type[i] = flag_names[idx_true]
        elif c > 1:
            anomaly_type[i] = "Multiple anomalies"

    # Future-looking target: anomaly within next 15 minutes (t+1 .. t+15)
    # Strictly excluded from all model input features!
    horizon = ath.prediction_horizon_min
    anomaly_within_15min = np.zeros(n, dtype=int)
    if n > 1:
        # Look ahead over next 1..horizon minutes using reversed rolling max
        future_shifted = pd.Series(anomaly_label).shift(-1, fill_value=0)
        # Reverse, take rolling max over `horizon` steps, reverse back
        rev_max = (
            future_shifted.iloc[::-1]
            .rolling(window=horizon, min_periods=1)
            .max()
            .iloc[::-1]
            .to_numpy(dtype=int)
        )
        anomaly_within_15min = rev_max
        anomaly_within_15min[-1] = 0

    ref_time_remaining = np.round(ref_min - elapsed, 2)

    return pd.DataFrame(
        {
            "transport_id": sensor_df["transport_id"].to_numpy(),
            "timestamp": sensor_df["timestamp"].to_numpy(),
            "elapsed_minutes": sensor_df["elapsed_minutes"].to_numpy(),
            "temperature_excursion_minutes": excursion_minutes.astype(int),
            "cumulative_temp_exposure_degree_hours": np.round(cum_deg_hours, 4),
            "preservation_risk": np.round(preservation_risk, 2),
            "system_risk": np.round(system_risk, 2),
            "TRI": np.round(tri, 2),
            "risk_level": risk_level,
            "anomaly_label": anomaly_label,
            "anomaly_type": anomaly_type,
            "anomaly_within_15min": anomaly_within_15min,
            "reference_time_remaining_min": ref_time_remaining,
        }
    )


def compute_all_risk_labels(sensor_df: pd.DataFrame) -> pd.DataFrame:
    """Compute risk_labels.csv DataFrame across all journeys."""
    parts = [
        compute_risk_labels_for_journey(group.sort_values("elapsed_minutes"))
        for _, group in sensor_df.groupby("transport_id", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)
