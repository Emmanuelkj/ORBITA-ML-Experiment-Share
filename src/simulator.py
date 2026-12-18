"""
Synthetic sensor and journey simulator for ORBITA.

Generates correlated minute-by-minute sensor time series for retrofitted
Static Cold Storage organ transport boxes under manual active cooling control.
All routes, coordinates, weather values, and sensor readings are synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config


@dataclass
class JourneySpec:
    transport_id: str
    organ_type: str
    preservation_solution: str
    preservation_method: str
    cooling_method: str
    cooling_control: str
    environment_profile: str
    external_temp_initial_c: float
    planned_duration_min: int
    actual_duration_min: int
    reference_duration_hours: float
    scenario_type: str
    synthetic_route: bool
    simulation_time_window_status: str
    sub_scenarios: Tuple[str, ...]


def _allocate_organ_counts(num_journeys: int) -> Dict[str, int]:
    """Return exact default organ counts for 1,000 journeys, or proportional counts otherwise."""
    if num_journeys == config.DEFAULT_NUM_JOURNEYS:
        return {name: cfg.default_count for name, cfg in config.ORGAN_CONFIGS.items()}

    total_default = sum(cfg.default_count for cfg in config.ORGAN_CONFIGS.values())
    raw = {
        name: (cfg.default_count / total_default) * num_journeys
        for name, cfg in config.ORGAN_CONFIGS.items()
    }
    counts = {name: int(np.floor(val)) for name, val in raw.items()}
    remainder = num_journeys - sum(counts.values())
    # Largest-remainder tie-breaking
    by_frac = sorted(raw.keys(), key=lambda k: raw[k] - counts[k], reverse=True)
    for name in by_frac[:remainder]:
        counts[name] += 1
    return counts


def _allocate_scenarios(num_journeys: int, rng: np.random.Generator) -> List[str]:
    """Assign primary scenarios according to configured probabilities, guaranteeing all 12 when N >= 12."""
    names = config.SCENARIO_NAMES
    probs = np.array([config.SCENARIO_PROBABILITIES[n] for n in names], dtype=float)
    probs = probs / probs.sum()

    chosen = list(rng.choice(names, size=num_journeys, replace=True, p=probs))
    if num_journeys >= len(names):
        counts = {n: chosen.count(n) for n in names}
        missing = [n for n, c in counts.items() if c == 0]
        for m in missing:
            # Replace one instance of the most frequent scenario
            donor = max(counts, key=lambda k: counts[k])
            idx = chosen.index(donor)
            chosen[idx] = m
            counts[donor] -= 1
            counts[m] += 1
    rng.shuffle(chosen)
    return chosen


def _choose_sub_scenarios(primary: str, rng: np.random.Generator) -> Tuple[str, ...]:
    """Expand 'Multiple simultaneous failures' into 2-3 correlated failure modes."""
    if primary != "Multiple simultaneous failures":
        return (primary,)
    pool = [
        "Gradual cooling degradation or ice depletion",
        "Lid opening",
        "Traffic delay",
        "Rough road",
        "Low battery",
        "Sensor malfunction",
        "GPS or network loss",
        "Poor initial cooling",
        "Overcooling",
        "Unexpected transport stop",
    ]
    k = int(rng.choice([2, 3], p=[0.70, 0.30]))
    selected = list(rng.choice(pool, size=k, replace=False))
    # Avoid contradictory cooling pair in the same journey
    if "Overcooling" in selected and "Gradual cooling degradation or ice depletion" in selected:
        selected.remove("Overcooling")
        if len(selected) < 2:
            selected.append("Rough road")
    return tuple(selected)


def _compute_time_window_status(
    actual_min: int, planned_min: int, reference_min: int
) -> str:
    if actual_min < planned_min - 15:
        return "early_completion"
    if actual_min <= planned_min:
        return "within_planned_window"
    if actual_min <= reference_min:
        return "delayed_within_reference"
    return "exceeded_reference_window"


def generate_journey_specs(
    num_journeys: int = config.DEFAULT_NUM_JOURNEYS,
    seed: int = config.DEFAULT_RANDOM_SEED,
) -> List[JourneySpec]:
    """Create metadata specifications for all synthetic journeys."""
    rng = np.random.default_rng(seed)

    organ_counts = _allocate_organ_counts(num_journeys)
    organ_list: List[str] = []
    for organ, cnt in organ_counts.items():
        organ_list.extend([organ] * cnt)
    rng.shuffle(organ_list)

    scenarios = _allocate_scenarios(num_journeys, rng)

    env_names = list(config.ENVIRONMENT_PROFILES.keys())
    env_probs = np.array([config.ENVIRONMENT_PROFILES[n].probability for n in env_names], dtype=float)
    env_choices = list(rng.choice(env_names, size=num_journeys, p=env_probs))

    sol_choices = list(
        rng.choice(
            config.PRESERVATION_SOLUTIONS,
            size=num_journeys,
            p=config.PRESERVATION_SOLUTION_PROBS,
        )
    )

    specs: List[JourneySpec] = []
    for idx in range(num_journeys):
        organ = organ_list[idx]
        ocfg = config.ORGAN_CONFIGS[organ]
        scenario = scenarios[idx]
        sub_scenarios = _choose_sub_scenarios(scenario, rng)
        env_name = env_choices[idx]
        env = config.ENVIRONMENT_PROFILES[env_name]

        ext_init = float(
            np.clip(
                rng.normal(env.temp_mean_c, env.temp_std_c),
                env.temp_min_c,
                env.temp_max_c,
            )
        )

        planned_hours = float(rng.uniform(ocfg.planning_min_hours, ocfg.planning_max_hours))
        planned_min = int(round(planned_hours * 60.0))
        ref_min = int(round(ocfg.reference_duration_hours * 60.0))

        # Base actual duration varies around reference duration (both early & delayed)
        base_factor = float(rng.normal(loc=1.0, scale=0.09))
        actual_min = int(round(ref_min * np.clip(base_factor, 0.72, 1.25)))

        if "Traffic delay" in sub_scenarios:
            delay_extra = int(round(ref_min * rng.uniform(0.15, 0.40)))
            actual_min += max(30, delay_extra)
        if "Unexpected transport stop" in sub_scenarios:
            stop_extra = int(rng.integers(25, 95))
            actual_min += stop_extra

        actual_min = max(60, actual_min)
        window_status = _compute_time_window_status(actual_min, planned_min, ref_min)

        specs.append(
            JourneySpec(
                transport_id=f"ORB-{idx + 1:04d}",
                organ_type=organ,
                preservation_solution=str(sol_choices[idx]),
                preservation_method=config.PRESERVATION_METHOD,
                cooling_method=config.COOLING_METHOD,
                cooling_control=config.COOLING_CONTROL,
                environment_profile=env_name,
                external_temp_initial_c=round(ext_init, 2),
                planned_duration_min=planned_min,
                actual_duration_min=actual_min,
                reference_duration_hours=ocfg.reference_duration_hours,
                scenario_type=scenario,
                synthetic_route=True,
                simulation_time_window_status=window_status,
                sub_scenarios=sub_scenarios,
            )
        )
    return specs


def _simulate_ambient(
    n_steps: int,
    env: config.EnvironmentProfile,
    ext_temp_init: float,
    start_hour: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate correlated external temperature and humidity time series."""
    t_hours = start_hour + np.arange(n_steps, dtype=float) / 60.0
    # Peak ambient temperature around 14:30 local time
    diurnal = env.temp_diurnal_amp_c * np.sin(2.0 * np.pi * (t_hours - 8.5) / 24.0)
    diurnal_offset = diurnal - diurnal[0]

    # Smooth AR(1) weather drift
    noise = rng.normal(0.0, 0.08, size=n_steps)
    ar = np.zeros(n_steps, dtype=float)
    for t in range(1, n_steps):
        ar[t] = 0.98 * ar[t - 1] + noise[t]

    temp_ext = np.clip(
        ext_temp_init + diurnal_offset + ar,
        env.temp_min_c,
        env.temp_max_c,
    )

    # Relative humidity moves inversely with temperature anomalies
    temp_anom = temp_ext - env.temp_mean_c
    hum_noise = rng.normal(0.0, 0.35, size=n_steps)
    hum_ar = np.zeros(n_steps, dtype=float)
    for t in range(1, n_steps):
        hum_ar[t] = 0.96 * hum_ar[t - 1] + hum_noise[t]

    hum_ext = np.clip(
        env.humidity_mean_pct - 1.6 * temp_anom + hum_ar,
        env.humidity_min_pct,
        env.humidity_max_pct,
    )
    return temp_ext, hum_ext


def _build_event_masks(
    n_steps: int, sub_scenarios: Tuple[str, ...], rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Create minute-level boolean/numeric event schedules for active scenarios."""
    masks: Dict[str, np.ndarray] = {
        "cooling_efficiency": np.ones(n_steps, dtype=float),
        "lid_open": np.zeros(n_steps, dtype=int),
        "lid_open_sec": np.zeros(n_steps, dtype=int),
        "traffic": np.zeros(n_steps, dtype=bool),
        "rough_road": np.zeros(n_steps, dtype=bool),
        "stop_event": np.zeros(n_steps, dtype=int),
        "gps_lost": np.zeros(n_steps, dtype=bool),
        "network_lost": np.zeros(n_steps, dtype=bool),
        "overcooling_active": np.zeros(n_steps, dtype=bool),
        "sensor_fault_mode": np.zeros(n_steps, dtype=int),  # 0=none, 1=nan, 2=stuck, 3=drift
    }

    def _window(min_len: int, max_len: int, start_frac: Tuple[float, float] = (0.10, 0.80)) -> Tuple[int, int]:
        s_lo = max(1, int(n_steps * start_frac[0]))
        s_hi = max(s_lo + 1, int(n_steps * start_frac[1]))
        start = int(rng.integers(s_lo, min(s_hi, max(s_lo + 1, n_steps - 2))))
        dur = int(rng.integers(min_len, max(min_len + 1, max_len + 1)))
        end = min(n_steps, start + dur)
        return start, end

    if "Gradual cooling degradation or ice depletion" in sub_scenarios:
        onset = int(rng.integers(max(10, int(0.15 * n_steps)), max(15, int(0.45 * n_steps))))
        floor_eff = float(rng.uniform(0.03, 0.14))
        ramp = np.linspace(1.0, floor_eff, max(1, n_steps - onset))
        masks["cooling_efficiency"][onset:] = ramp

    if "Lid opening" in sub_scenarios:
        n_events = int(rng.integers(1, 4))
        for _ in range(n_events):
            s, e = _window(2, min(6, max(3, n_steps // 20)))
            masks["lid_open"][s:e] = 1
            masks["lid_open_sec"][s:e] = rng.integers(15, 61, size=(e - s))

    if "Traffic delay" in sub_scenarios:
        n_events = int(rng.integers(1, 3))
        for _ in range(n_events):
            s, e = _window(max(15, int(0.12 * n_steps)), max(30, int(0.30 * n_steps)))
            masks["traffic"][s:e] = True

    if "Rough road" in sub_scenarios:
        n_events = int(rng.integers(1, 3))
        for _ in range(n_events):
            s, e = _window(max(10, int(0.08 * n_steps)), max(20, int(0.22 * n_steps)))
            masks["rough_road"][s:e] = True

    if "Unexpected transport stop" in sub_scenarios:
        n_events = int(rng.integers(1, 3))
        for _ in range(n_events):
            s, e = _window(15, min(65, max(20, n_steps // 5)))
            masks["stop_event"][s:e] = 1

    if "GPS or network loss" in sub_scenarios:
        mode = str(rng.choice(["gps", "network", "both"], p=[0.35, 0.35, 0.30]))
        n_events = int(rng.integers(1, 3))
        for _ in range(n_events):
            s, e = _window(max(10, int(0.08 * n_steps)), max(25, int(0.25 * n_steps)))
            if mode in ("gps", "both"):
                masks["gps_lost"][s:e] = True
            if mode in ("network", "both"):
                masks["network_lost"][s:e] = True

    if "Overcooling" in sub_scenarios:
        n_events = int(rng.integers(1, 3))
        for _ in range(n_events):
            s, e = _window(max(18, int(0.10 * n_steps)), max(35, int(0.25 * n_steps)))
            masks["overcooling_active"][s:e] = True

    if "Sensor malfunction" in sub_scenarios:
        n_events = int(rng.integers(1, 3))
        fault_type = int(rng.choice([1, 2, 3], p=[0.40, 0.30, 0.30]))
        for _ in range(n_events):
            s, e = _window(max(10, int(0.08 * n_steps)), max(25, int(0.22 * n_steps)))
            masks["sensor_fault_mode"][s:e] = fault_type

    return masks


def simulate_journey(
    spec: JourneySpec,
    base_timestamp: datetime,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Simulate minute-by-minute sensor records for a single JourneySpec.

    Returns a DataFrame matching the sensor_readings.csv schema.
    """
    n_steps = spec.actual_duration_min
    env = config.ENVIRONMENT_PROFILES[spec.environment_profile]
    phys = config.PHYSICS
    sub = spec.sub_scenarios

    start_hour = float(rng.uniform(0.0, 24.0))
    temp_ext, hum_ext = _simulate_ambient(
        n_steps, env, spec.external_temp_initial_c, start_hour, rng
    )
    masks = _build_event_masks(n_steps, sub, rng)

    # Initial internal state
    if "Poor initial cooling" in sub:
        t_true_0 = float(rng.uniform(5.8, 9.5))
    else:
        t_true_0 = float(rng.uniform(1.2, 3.0))

    # Initial battery state
    if "Low battery" in sub:
        battery_0 = float(rng.uniform(38.0, 58.0))
        end_target = float(rng.uniform(1.0, 10.0))
        target_avg_drain = (battery_0 - end_target) / max(1, n_steps)
        nominal_avg_drain = 0.55 * phys.battery_cooling_drain_per_min + 0.45 * phys.battery_idle_drain_per_min
        drain_mult = target_avg_drain / nominal_avg_drain
    else:
        battery_0 = float(rng.uniform(88.0, 100.0))
        # Ensure normal trips don't run out of battery prematurely on 36h journeys
        max_viable_drain = 76.0 / max(1, n_steps)
        drain_mult = min(1.0, max_viable_drain / phys.battery_cooling_drain_per_min)

    # Manual operator control state (NOT an automatic thermostat):
    # Operator checks periodically with variable attention intervals and acts on observed readings.
    cooling_on = bool(t_true_0 > 3.1)
    next_check_min = int(rng.integers(8, 22))
    operator_on_thresh = float(rng.uniform(2.6, 3.2))
    operator_off_thresh = float(rng.uniform(0.9, 1.5))

    # Arrays for state evolution
    t_true = np.zeros(n_steps, dtype=float)
    hum_int = np.zeros(n_steps, dtype=float)
    battery = np.zeros(n_steps, dtype=float)
    manual_cmd: List[str] = ["NONE"] * n_steps
    cooling_status: List[str] = ["OFF"] * n_steps

    t_true[0] = t_true_0
    hum_int[0] = float(np.clip(rng.normal(56.0, 4.0), 40.0, 75.0))
    battery[0] = battery_0

    insulation_factor = float(rng.uniform(0.85, 1.20))

    for t in range(n_steps):
        if t > 0:
            prev_t = t_true[t - 1]
            prev_batt = battery[t - 1]

            # Manual operator check schedule
            if masks["overcooling_active"][t]:
                # Operator leaves cooling ON or forgets to turn OFF during overcooling window
                if not cooling_on and prev_batt > phys.cooling_cutoff_battery_pct:
                    cooling_on = True
                    manual_cmd[t] = "COOLING_ON"
            elif t >= next_check_min:
                # Operator inspects box temperature (with slight human perception noise)
                observed_t = prev_t + rng.normal(0.0, 0.15)
                if not cooling_on and observed_t >= operator_on_thresh and prev_batt > phys.cooling_cutoff_battery_pct:
                    cooling_on = True
                    manual_cmd[t] = "COOLING_ON"
                elif cooling_on and observed_t <= operator_off_thresh:
                    cooling_on = False
                    manual_cmd[t] = "COOLING_OFF"
                # Next operator check in 10-26 minutes
                next_check_min = t + int(rng.integers(10, 27))

            # Battery cutoff overrides cooling capability
            if prev_batt <= phys.cooling_cutoff_battery_pct:
                cooling_on = False
                cooling_status[t] = "UNAVAILABLE"
                eff_cooling_power = 0.0
            elif cooling_on:
                eff_factor = masks["cooling_efficiency"][t]
                if prev_batt <= phys.low_battery_threshold_pct:
                    eff_factor *= 0.45
                if eff_factor < 0.70 or prev_batt <= phys.low_battery_threshold_pct:
                    cooling_status[t] = "DEGRADED"
                else:
                    cooling_status[t] = "ON"
                eff_cooling_power = phys.active_cooling_power_c_per_min * eff_factor
            else:
                cooling_status[t] = "OFF"
                eff_cooling_power = 0.0

            # Thermal inertia update
            heat_k = phys.base_insulation_k * insulation_factor
            if masks["lid_open"][t]:
                heat_k += phys.lid_open_heat_leak_k * (masks["lid_open_sec"][t] / 60.0)

            ambient_heat_flux = heat_k * (temp_ext[t] - prev_t)
            evap_target = (
                phys.overcooling_evaporator_target_c
                if masks["overcooling_active"][t]
                else phys.evaporator_target_c
            )
            cooling_flux = (
                eff_cooling_power * np.tanh((prev_t - evap_target) / 1.5)
                if eff_cooling_power > 0.0
                else 0.0
            )
            # Slow thermal disturbance
            thermal_noise = float(rng.normal(0.0, 0.015))
            t_true[t] = prev_t + ambient_heat_flux - cooling_flux + thermal_noise

            # Internal humidity thermal & lid coupling
            hum_leak_k = 0.004 + (0.09 * (masks["lid_open_sec"][t] / 60.0) if masks["lid_open"][t] else 0.0)
            hum_target = hum_ext[t] if masks["lid_open"][t] else 55.0 + 0.12 * (hum_ext[t] - 55.0)
            hum_int[t] = float(
                np.clip(
                    hum_int[t - 1] + hum_leak_k * (hum_target - hum_int[t - 1]) + rng.normal(0.0, 0.15),
                    25.0,
                    95.0,
                )
            )

            # Battery depletion
            drain = (
                phys.battery_cooling_drain_per_min if cooling_on else phys.battery_idle_drain_per_min
            ) * drain_mult
            if masks["lid_open"][t]:
                drain *= 1.15
            battery[t] = float(np.clip(prev_batt - drain, 0.0, 100.0))
        else:
            if battery[0] <= phys.cooling_cutoff_battery_pct:
                cooling_status[0] = "UNAVAILABLE"
                cooling_on = False
            else:
                cooling_status[0] = "ON" if cooling_on else "OFF"
                if cooling_on:
                    manual_cmd[0] = "COOLING_ON"

    # Dual internal temperature sensors with slight physical offset & measurement noise
    sensor2_bias = float(rng.normal(0.0, phys.sensor_offset_std_c))
    t_s1 = t_true + rng.normal(0.0, phys.sensor_noise_std_c, size=n_steps)
    t_s2 = t_true + sensor2_bias + rng.normal(0.0, phys.sensor_noise_std_c, size=n_steps)

    # Apply realistic sensor malfunction to one sensor (or alternating) when active
    fault_modes = masks["sensor_fault_mode"]
    sensor_fault = (fault_modes > 0).astype(int)
    if np.any(sensor_fault):
        fault_target = int(rng.choice([1, 2]))
        target_arr = t_s1 if fault_target == 1 else t_s2
        drift_val = 0.0
        stuck_val: Optional[float] = None
        for t in range(n_steps):
            fm = fault_modes[t]
            if fm == 0:
                drift_val = 0.0
                stuck_val = None
            elif fm == 1:  # missing
                target_arr[t] = np.nan
            elif fm == 2:  # stuck
                if stuck_val is None:
                    stuck_val = float(target_arr[max(0, t - 1)])
                target_arr[t] = stuck_val
            elif fm == 3:  # drift (realistic faulty thermistor offset capped at +12C)
                drift_val = min(12.0, drift_val + float(rng.normal(0.28, 0.10)))
                target_arr[t] = target_arr[t] + drift_val

    # Vectorized sub-minute shock and vibration synthesis
    sub_n = phys.sub_minute_samples
    base_vib = rng.normal(loc=phys.normal_vibration_mean_g, scale=0.04, size=(n_steps, sub_n))
    impulses = rng.exponential(scale=0.14, size=(n_steps, sub_n))
    # Occasional normal road bumps
    bump_mask = rng.random(size=(n_steps, sub_n)) < 0.04
    samples = np.abs(base_vib) + bump_mask * impulses

    rough_idx = masks["rough_road"]
    if np.any(rough_idx):
        n_r = int(np.sum(rough_idx))
        rough_vib = np.abs(
            rng.normal(loc=phys.rough_road_vibration_mean_g, scale=0.18, size=(n_r, sub_n))
        )
        rough_imp = rng.exponential(scale=0.95, size=(n_r, sub_n))
        rough_bumps = rng.random(size=(n_r, sub_n)) < 0.35
        samples[rough_idx] = rough_vib + rough_bumps * rough_imp

    # Zero out motion shock/vib during unexpected stops (idling vehicle)
    stop_idx = masks["stop_event"] == 1
    if np.any(stop_idx):
        n_s = int(np.sum(stop_idx))
        samples[stop_idx] = np.abs(rng.normal(loc=0.03, scale=0.015, size=(n_s, sub_n)))

    shock_peak_g = np.round(samples.max(axis=1), 3)
    vibration_rms_g = np.round(np.sqrt(np.mean(samples ** 2, axis=1)), 3)

    # Speed profile (km/h)
    base_speed = float(rng.uniform(44.0, 62.0))
    speed_ar = np.zeros(n_steps, dtype=float)
    speed_ar[0] = base_speed
    s_noise = rng.normal(0.0, 2.2, size=n_steps)
    for t in range(1, n_steps):
        speed_ar[t] = 0.85 * speed_ar[t - 1] + 0.15 * base_speed + s_noise[t]
    speed_kmh = np.clip(speed_ar, 20.0, 85.0)
    if np.any(masks["traffic"]):
        speed_kmh[masks["traffic"]] = np.clip(
            rng.normal(12.0, 4.5, size=int(np.sum(masks["traffic"]))), 2.0, 25.0
        )
    if np.any(rough_idx):
        speed_kmh[rough_idx] = np.clip(speed_kmh[rough_idx] * 0.65, 10.0, 48.0)
    if np.any(stop_idx):
        speed_kmh[stop_idx] = 0.0

    # Synthetic route coordinates within Kerala-like bounding box
    lat0 = float(rng.uniform(config.KERALA_LAT_BOUNDS[0] + 0.2, config.KERALA_LAT_BOUNDS[1] - 0.2))
    lon0 = float(rng.uniform(config.KERALA_LON_BOUNDS[0] + 0.15, config.KERALA_LON_BOUNDS[1] - 0.15))
    bearing = float(rng.uniform(0.0, 2.0 * np.pi))
    # Approximate km per degree (~111 km lat, ~109 km lon near 10 deg N)
    lat = np.zeros(n_steps, dtype=float)
    lon = np.zeros(n_steps, dtype=float)
    lat[0], lon[0] = lat0, lon0
    for t in range(1, n_steps):
        dist_km = speed_kmh[t] / 60.0
        # Gentle meandering synthetic route + bounce inside bounds
        bearing_t = bearing + 0.35 * np.sin(2.0 * np.pi * t / max(60, n_steps // 2))
        dlat = (dist_km * np.cos(bearing_t)) / 111.0
        dlon = (dist_km * np.sin(bearing_t)) / 109.0
        cand_lat = lat[t - 1] + dlat
        cand_lon = lon[t - 1] + dlon
        if not (config.KERALA_LAT_BOUNDS[0] <= cand_lat <= config.KERALA_LAT_BOUNDS[1]):
            bearing = -bearing + np.pi
            cand_lat = np.clip(cand_lat, *config.KERALA_LAT_BOUNDS)
        if not (config.KERALA_LON_BOUNDS[0] <= cand_lon <= config.KERALA_LON_BOUNDS[1]):
            bearing = -bearing
            cand_lon = np.clip(cand_lon, *config.KERALA_LON_BOUNDS)
        lat[t], lon[t] = cand_lat, cand_lon

    gps_status = np.where(masks["gps_lost"], "LOST", "OK")
    network_status = np.where(masks["network_lost"], "OFFLINE", "ONLINE")

    # During GPS loss, local ESP32 continues recording temperature/battery/shock,
    # while GPS coordinates are unavailable (NaN)
    lat_out = np.where(masks["gps_lost"], np.nan, np.round(lat, 6))
    lon_out = np.where(masks["gps_lost"], np.nan, np.round(lon, 6))

    elapsed = np.arange(n_steps, dtype=int)
    timestamps = [
        (base_timestamp + timedelta(minutes=int(m))).isoformat() for m in elapsed
    ]

    return pd.DataFrame(
        {
            "transport_id": spec.transport_id,
            "timestamp": timestamps,
            "elapsed_minutes": elapsed,
            "organ_type": spec.organ_type,
            "preservation_solution": spec.preservation_solution,
            "temperature_internal_1": np.round(t_s1, 3),
            "temperature_internal_2": np.round(t_s2, 3),
            "temperature_external": np.round(temp_ext, 2),
            "humidity_internal": np.round(hum_int, 2),
            "humidity_external": np.round(hum_ext, 2),
            "shock_peak_g": shock_peak_g,
            "vibration_rms_g": vibration_rms_g,
            "lid_open": masks["lid_open"],
            "lid_open_duration_sec": masks["lid_open_sec"],
            "manual_cooling_command": manual_cmd,
            "cooling_status": cooling_status,
            "battery_percentage": np.round(battery, 2),
            "latitude": lat_out,
            "longitude": lon_out,
            "speed_kmh": np.round(speed_kmh, 2),
            "gps_status": gps_status,
            "network_status": network_status,
            "sensor_fault": sensor_fault,
            "stop_event": masks["stop_event"],
        }
    )


def simulate_all_journeys(
    specs: List[JourneySpec],
    seed: int = config.DEFAULT_RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate all journeys and return (journeys_df, sensor_readings_df)."""
    rng = np.random.default_rng(seed + 1000)
    base_dt = datetime.fromisoformat(config.SIMULATION_START_ISO)

    journey_rows = []
    sensor_dfs = []
    for idx, spec in enumerate(specs):
        # Stagger synthetic start times across days
        journey_start = base_dt + timedelta(minutes=int(idx * 47))
        df_s = simulate_journey(spec, journey_start, rng)
        sensor_dfs.append(df_s)
        journey_rows.append(
            {
                "transport_id": spec.transport_id,
                "organ_type": spec.organ_type,
                "preservation_solution": spec.preservation_solution,
                "preservation_method": spec.preservation_method,
                "cooling_method": spec.cooling_method,
                "cooling_control": spec.cooling_control,
                "environment_profile": spec.environment_profile,
                "external_temp_initial_c": spec.external_temp_initial_c,
                "planned_duration_min": spec.planned_duration_min,
                "actual_duration_min": spec.actual_duration_min,
                "reference_duration_hours": spec.reference_duration_hours,
                "scenario_type": spec.scenario_type,
                "synthetic_route": spec.synthetic_route,
                "simulation_time_window_status": spec.simulation_time_window_status,
            }
        )

    journeys_df = pd.DataFrame(journey_rows)
    sensor_df = pd.concat(sensor_dfs, ignore_index=True)
    return journeys_df, sensor_df
