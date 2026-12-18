"""Unit tests for the ORBITA rule-based Transport Risk Index (TRI) engine."""

import numpy as np
import pandas as pd

from risk_engine import classify_tri, compute_risk_labels_for_journey


def _make_dummy_journey(
    n_minutes: int = 30,
    temp: float = 2.0,
    shock: float = 0.3,
    vib: float = 0.1,
    battery: float = 95.0,
    gps_status: str = "OK",
    network_status: str = "ONLINE",
    sensor_fault: int = 0,
    cooling_status: str = "ON",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transport_id": ["ORB-TEST"] * n_minutes,
            "timestamp": [f"2026-01-15T06:{m:02d}:00" for m in range(n_minutes)],
            "elapsed_minutes": np.arange(n_minutes),
            "organ_type": ["Heart"] * n_minutes,
            "preservation_solution": ["UW"] * n_minutes,
            "temperature_internal_1": [temp] * n_minutes,
            "temperature_internal_2": [temp + 0.05] * n_minutes,
            "temperature_external": [32.0] * n_minutes,
            "humidity_internal": [55.0] * n_minutes,
            "humidity_external": [75.0] * n_minutes,
            "shock_peak_g": [shock] * n_minutes,
            "vibration_rms_g": [vib] * n_minutes,
            "lid_open": [0] * n_minutes,
            "lid_open_duration_sec": [0] * n_minutes,
            "manual_cooling_command": ["NONE"] * n_minutes,
            "cooling_status": [cooling_status] * n_minutes,
            "battery_percentage": [battery] * n_minutes,
            "latitude": [10.0] * n_minutes,
            "longitude": [76.2] * n_minutes,
            "speed_kmh": [50.0] * n_minutes,
            "gps_status": [gps_status] * n_minutes,
            "network_status": [network_status] * n_minutes,
            "sensor_fault": [sensor_fault] * n_minutes,
            "stop_event": [0] * n_minutes,
        }
    )


def test_tri_bounds_and_risk_classification():
    vals = np.array([0.0, 25.0, 25.5, 50.0, 50.5, 75.0, 75.5, 100.0])
    cats = list(classify_tri(vals))
    assert cats == ["Low", "Low", "Moderate", "Moderate", "High", "High", "Critical", "Critical"]

    # High stress journey stays clamped within [0, 100]
    df_high = _make_dummy_journey(
        n_minutes=60, temp=12.0, shock=5.0, vib=2.0, battery=2.0, sensor_fault=1, cooling_status="UNAVAILABLE"
    )
    risk = compute_risk_labels_for_journey(df_high)
    assert risk["preservation_risk"].between(0.0, 100.0).all()
    assert risk["system_risk"].between(0.0, 100.0).all()
    assert risk["TRI"].between(0.0, 100.0).all()
    assert (risk["risk_level"] == classify_tri(risk["TRI"].to_numpy())).all()


def test_preservation_and_system_risk_separation():
    df_clean = _make_dummy_journey(n_minutes=20, temp=2.0)
    df_comm_loss = _make_dummy_journey(
        n_minutes=20, temp=2.0, gps_status="LOST", network_status="OFFLINE", battery=10.0, sensor_fault=1
    )

    risk_clean = compute_risk_labels_for_journey(df_clean)
    risk_loss = compute_risk_labels_for_journey(df_comm_loss)

    # Preservation risk must remain identical when only system/comms issues occur
    assert np.allclose(risk_clean["preservation_risk"], risk_loss["preservation_risk"])
    # System risk must increase
    assert (risk_loss["system_risk"] > risk_clean["system_risk"]).all()


def test_missing_sensor_handling_and_future_target():
    df = _make_dummy_journey(n_minutes=25, temp=2.0)
    # Inject NaN sensor readings and a single temperature excursion at t=20
    df.loc[5:8, "temperature_internal_1"] = np.nan
    df.loc[20, "temperature_internal_1"] = 6.5
    df.loc[20, "temperature_internal_2"] = 6.5

    risk = compute_risk_labels_for_journey(df)
    assert not risk["TRI"].isna().any()
    assert risk.loc[20, "anomaly_label"] == 1
    assert risk.loc[20, "anomaly_type"] == "Temperature excursion"
    # t=10 is 10 minutes before t=20 -> anomaly_within_15min must be 1
    assert risk.loc[10, "anomaly_within_15min"] == 1
    # t=2 is 18 minutes before t=20 -> anomaly_within_15min must be 0
    assert risk.loc[2, "anomaly_within_15min"] == 0
