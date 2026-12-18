"""Unit and integration tests for the ORBITA synthetic simulator."""

from datetime import datetime
import numpy as np
import pandas as pd

import config
from simulator import (
    generate_journey_specs,
    simulate_all_journeys,
    simulate_journey,
)


def test_default_1000_journey_organ_and_scenario_counts():
    specs = generate_journey_specs(num_journeys=1000, seed=42)
    assert len(specs) == 1000

    organ_counts = pd.Series([s.organ_type for s in specs]).value_counts().to_dict()
    assert organ_counts == {"Kidney": 350, "Liver": 300, "Heart": 200, "Lungs": 150}
    assert "Cornea" not in organ_counts

    scenarios = {s.scenario_type for s in specs}
    assert scenarios == set(config.SCENARIO_NAMES)


def test_sequential_timestamps_and_bounds():
    specs = generate_journey_specs(num_journeys=12, seed=7)
    journeys_df, sensor_df = simulate_all_journeys(specs, seed=7)

    assert len(journeys_df) == 12
    assert journeys_df["synthetic_route"].all()

    for tid, grp in sensor_df.groupby("transport_id"):
        grp = grp.reset_index(drop=True)
        elapsed = grp["elapsed_minutes"].to_numpy()
        assert np.array_equal(elapsed, np.arange(len(grp)))

        ts = pd.to_datetime(grp["timestamp"])
        diffs = ts.diff().dropna().dt.total_seconds().to_numpy()
        assert np.all(diffs == 60.0), f"Non-sequential timestamps in {tid}"

        # Battery stays in [0, 100]
        assert grp["battery_percentage"].between(0.0, 100.0).all()

        # Available GPS coordinates remain within synthetic Kerala bounds
        valid_gps = grp[grp["gps_status"] == "OK"]
        if not valid_gps.empty:
            assert valid_gps["latitude"].between(*config.KERALA_LAT_BOUNDS).all()
            assert valid_gps["longitude"].between(*config.KERALA_LON_BOUNDS).all()


def test_scenario_specific_sensor_consistency():
    rng = np.random.default_rng(123)
    base_dt = datetime.fromisoformat(config.SIMULATION_START_ISO)

    # Poor initial cooling starts > 4C
    specs = generate_journey_specs(num_journeys=24, seed=99)
    poor_spec = next(s for s in specs if s.scenario_type == "Poor initial cooling")
    df_poor = simulate_journey(poor_spec, base_dt, rng)
    assert df_poor["temperature_internal_1"].iloc[0] > 4.0

    # Rough road produces elevated shock/vibration compared to normal transport
    rough_spec = next(s for s in specs if s.scenario_type == "Rough road")
    normal_spec = next(s for s in specs if s.scenario_type == "Normal transport")
    df_rough = simulate_journey(rough_spec, base_dt, rng)
    df_norm = simulate_journey(normal_spec, base_dt, rng)
    assert df_rough["shock_peak_g"].max() > df_norm["shock_peak_g"].median()
    assert df_rough["vibration_rms_g"].max() > df_norm["vibration_rms_g"].median()

    # Unexpected stop produces stop_event == 1 with 0 km/h speed
    stop_spec = next(s for s in specs if s.scenario_type == "Unexpected transport stop")
    df_stop = simulate_journey(stop_spec, base_dt, rng)
    stopped_rows = df_stop[df_stop["stop_event"] == 1]
    assert not stopped_rows.empty
    assert (stopped_rows["speed_kmh"] == 0.0).all()

    # Sensor malfunction triggers sensor_fault == 1
    fault_spec = next(s for s in specs if s.scenario_type == "Sensor malfunction")
    df_fault = simulate_journey(fault_spec, base_dt, rng)
    assert (df_fault["sensor_fault"] == 1).any()

    # Gradual cooling degradation degrades cooling_status and warms box
    deg_spec = next(s for s in specs if s.scenario_type == "Gradual cooling degradation or ice depletion")
    df_deg = simulate_journey(deg_spec, base_dt, rng)
    assert (df_deg["cooling_status"] == "DEGRADED").any()

    # Lid opening opens lid and logs non-zero open duration
    lid_spec = next(s for s in specs if s.scenario_type == "Lid opening")
    df_lid = simulate_journey(lid_spec, base_dt, rng)
    assert (df_lid["lid_open"] == 1).any()
    assert df_lid["lid_open_duration_sec"].sum() > 0

    # Traffic delay extends actual duration beyond planned/reference
    traf_spec = next(s for s in specs if s.scenario_type == "Traffic delay")
    assert traf_spec.actual_duration_min > traf_spec.planned_duration_min

    # Low battery drops into <= 20% low-battery region
    batt_spec = next(s for s in specs if s.scenario_type == "Low battery")
    df_batt = simulate_journey(batt_spec, base_dt, rng)
    assert df_batt["battery_percentage"].min() <= config.ANOMALY_THRESHOLDS.low_battery_pct

    # GPS or network loss causes outage while local temperature recording continues
    comm_spec = next(s for s in specs if s.scenario_type == "GPS or network loss")
    df_comm = simulate_journey(comm_spec, base_dt, rng)
    assert (df_comm["gps_status"] == "LOST").any() or (df_comm["network_status"] == "OFFLINE").any()
    assert df_comm["temperature_internal_1"].notna().all()

    # Overcooling drives temperature below 0C
    over_spec = next(s for s in specs if s.scenario_type == "Overcooling")
    df_over = simulate_journey(over_spec, base_dt, rng)
    assert df_over[["temperature_internal_1", "temperature_internal_2"]].min().min() < 0.0

    # Multiple simultaneous failures expands into >= 2 sub-scenarios
    multi_spec = next(s for s in specs if s.scenario_type == "Multiple simultaneous failures")
    assert len(multi_spec.sub_scenarios) >= 2


def test_manual_operator_cooling_and_battery_drain():
    rng = np.random.default_rng(55)
    base_dt = datetime.fromisoformat(config.SIMULATION_START_ISO)
    specs = generate_journey_specs(num_journeys=24, seed=55)
    norm_spec = next(s for s in specs if s.scenario_type == "Normal transport" and s.organ_type == "Kidney")
    df = simulate_journey(norm_spec, base_dt, rng)

    cmds = df[df["manual_cooling_command"] != "NONE"]
    assert not cmds.empty
    on_cmds = cmds[cmds["manual_cooling_command"] == "COOLING_ON"]
    off_cmds = cmds[cmds["manual_cooling_command"] == "COOLING_OFF"]
    assert (on_cmds["cooling_status"] == "ON").all()
    assert (off_cmds["cooling_status"] == "OFF").all()
    # Non-thermostat manual control: operator triggers vary across checks
    if len(on_cmds) >= 2:
        assert on_cmds["temperature_internal_1"].std() > 0.01

    # Active cooling consumes more battery per minute than idle OFF
    df["batt_drop"] = -df["battery_percentage"].diff()
    mean_drop_on = df.loc[df["cooling_status"] == "ON", "batt_drop"].mean()
    mean_drop_off = df.loc[df["cooling_status"] == "OFF", "batt_drop"].mean()
    assert mean_drop_on > mean_drop_off
