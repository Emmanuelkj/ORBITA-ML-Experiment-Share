"""
Central configuration for the ORBITA Synthetic Dataset Generator and ML Pipeline.

All parameters here represent synthetic engineering simulation assumptions for
retrofitted Static Cold Storage (SCS) organ transport boxes with active cooling
under manual operator control. They are NOT clinically validated thresholds.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def resolve_dataset_path(path: str | Path) -> Path:
    """Resolve a CSV dataset path, falling back automatically to .csv.gz if compressed."""
    p = Path(path)
    if p.exists():
        return p
    gz = Path(str(p) + ".gz")
    if gz.exists():
        return gz
    return p


# ---------------------------------------------------------------------------
# Simulation defaults
# ---------------------------------------------------------------------------
DEFAULT_NUM_JOURNEYS: int = 1000
DEFAULT_RANDOM_SEED: int = 42
DATASET_INTERVAL_MINUTES: int = 1
SIMULATION_START_ISO: str = "2026-01-15T06:00:00"

PRESERVATION_METHOD: str = "Static Cold Storage"
COOLING_METHOD: str = "Active cooling"
COOLING_CONTROL: str = "Manual operator control"
PRESERVATION_SOLUTIONS: Tuple[str, ...] = ("UW", "HTK")
PRESERVATION_SOLUTION_PROBS: Tuple[float, ...] = (0.65, 0.35)

# Target internal temperature engineering band (Celsius)
TARGET_TEMP_MIN_C: float = 0.0
TARGET_TEMP_MAX_C: float = 4.0
TARGET_TEMP_NOMINAL_C: float = 2.0


# ---------------------------------------------------------------------------
# Organ configuration (excludes cornea in this version)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OrganConfig:
    name: str
    default_count: int
    reference_duration_hours: float
    planning_min_hours: float
    planning_max_hours: float


ORGAN_CONFIGS: Dict[str, OrganConfig] = {
    "Kidney": OrganConfig(
        name="Kidney",
        default_count=350,
        reference_duration_hours=30.0,
        planning_min_hours=24.0,
        planning_max_hours=36.0,
    ),
    "Liver": OrganConfig(
        name="Liver",
        default_count=300,
        reference_duration_hours=10.0,
        planning_min_hours=8.0,
        planning_max_hours=12.0,
    ),
    "Heart": OrganConfig(
        name="Heart",
        default_count=200,
        reference_duration_hours=5.0,
        planning_min_hours=4.0,
        planning_max_hours=6.0,
    ),
    "Lungs": OrganConfig(
        name="Lungs",
        default_count=150,
        reference_duration_hours=5.0,
        planning_min_hours=4.0,
        planning_max_hours=6.0,
    ),
}

ORGAN_NAMES: List[str] = list(ORGAN_CONFIGS.keys())


# ---------------------------------------------------------------------------
# Environmental profiles (synthetic Indian ambient profiles)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnvironmentProfile:
    name: str
    probability: float
    temp_mean_c: float
    temp_std_c: float
    temp_diurnal_amp_c: float
    temp_min_c: float
    temp_max_c: float
    humidity_mean_pct: float
    humidity_std_pct: float
    humidity_min_pct: float
    humidity_max_pct: float


ENVIRONMENT_PROFILES: Dict[str, EnvironmentProfile] = {
    "Hot and humid": EnvironmentProfile(
        name="Hot and humid",
        probability=0.35,
        temp_mean_c=33.0,
        temp_std_c=2.0,
        temp_diurnal_amp_c=3.5,
        temp_min_c=27.0,
        temp_max_c=40.0,
        humidity_mean_pct=80.0,
        humidity_std_pct=6.0,
        humidity_min_pct=62.0,
        humidity_max_pct=96.0,
    ),
    "Hot and dry": EnvironmentProfile(
        name="Hot and dry",
        probability=0.25,
        temp_mean_c=37.5,
        temp_std_c=2.5,
        temp_diurnal_amp_c=5.5,
        temp_min_c=29.0,
        temp_max_c=45.0,
        humidity_mean_pct=28.0,
        humidity_std_pct=6.0,
        humidity_min_pct=14.0,
        humidity_max_pct=48.0,
    ),
    "Moderate": EnvironmentProfile(
        name="Moderate",
        probability=0.25,
        temp_mean_c=26.0,
        temp_std_c=2.0,
        temp_diurnal_amp_c=3.0,
        temp_min_c=20.0,
        temp_max_c=32.0,
        humidity_mean_pct=58.0,
        humidity_std_pct=7.0,
        humidity_min_pct=40.0,
        humidity_max_pct=78.0,
    ),
    "Cooler conditions": EnvironmentProfile(
        name="Cooler conditions",
        probability=0.15,
        temp_mean_c=17.5,
        temp_std_c=2.0,
        temp_diurnal_amp_c=3.0,
        temp_min_c=10.0,
        temp_max_c=24.0,
        humidity_mean_pct=65.0,
        humidity_std_pct=8.0,
        humidity_min_pct=42.0,
        humidity_max_pct=88.0,
    ),
}


# ---------------------------------------------------------------------------
# Twelve transport scenarios (probabilities must sum to 1.0)
# ---------------------------------------------------------------------------
SCENARIO_PROBABILITIES: Dict[str, float] = {
    "Normal transport": 0.30,
    "Gradual cooling degradation or ice depletion": 0.08,
    "Lid opening": 0.07,
    "Traffic delay": 0.08,
    "Rough road": 0.07,
    "Low battery": 0.07,
    "Sensor malfunction": 0.06,
    "GPS or network loss": 0.06,
    "Poor initial cooling": 0.06,
    "Overcooling": 0.05,
    "Unexpected transport stop": 0.05,
    "Multiple simultaneous failures": 0.05,
}

SCENARIO_NAMES: List[str] = list(SCENARIO_PROBABILITIES.keys())


# ---------------------------------------------------------------------------
# Geographic synthetic bounds (Kerala-like bounding box, strictly synthetic)
# ---------------------------------------------------------------------------
KERALA_LAT_BOUNDS: Tuple[float, float] = (8.40, 12.50)
KERALA_LON_BOUNDS: Tuple[float, float] = (74.95, 77.35)


# ---------------------------------------------------------------------------
# Physics & sensor simulation parameters (engineering assumptions)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PhysicsConfig:
    base_insulation_k: float = 0.0020
    lid_open_heat_leak_k: float = 0.032
    active_cooling_power_c_per_min: float = 0.165
    evaporator_target_c: float = 0.7
    overcooling_evaporator_target_c: float = -2.4
    sensor_offset_std_c: float = 0.12
    sensor_noise_std_c: float = 0.05
    sub_minute_samples: int = 12
    normal_shock_mean_g: float = 0.35
    normal_vibration_mean_g: float = 0.12
    rough_road_shock_mean_g: float = 2.10
    rough_road_vibration_mean_g: float = 0.65
    battery_idle_drain_per_min: float = 0.014
    battery_cooling_drain_per_min: float = 0.036
    low_battery_threshold_pct: float = 15.0
    cooling_cutoff_battery_pct: float = 5.0


PHYSICS = PhysicsConfig()


# ---------------------------------------------------------------------------
# Anomaly detection thresholds (simulated engineering conditions)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnomalyThresholds:
    temp_high_c: float = 4.0
    temp_low_c: float = 0.0
    shock_excessive_g: float = 2.0
    vibration_excessive_g: float = 0.55
    low_battery_pct: float = 20.0
    prediction_horizon_min: int = 15


ANOMALY_THRESHOLDS = AnomalyThresholds()


# ---------------------------------------------------------------------------
# Rule-based Transport Risk Index (TRI) weights and engineering assumptions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TRIConfig:
    preservation_weight: float = 0.80
    system_weight: float = 0.20

    pres_temp_exposure_weight: float = 0.40
    pres_cit_weight: float = 0.25
    pres_temp_trend_weight: float = 0.15
    pres_cooling_perf_weight: float = 0.20

    sys_shock_weight: float = 0.30
    sys_vibration_weight: float = 0.20
    sys_lid_weight: float = 0.20
    sys_battery_weight: float = 0.20
    sys_sensor_reliability_weight: float = 0.10

    max_deg_hours_ref: float = 2.5
    max_instant_dev_c_ref: float = 3.5
    max_slope_c_per_min_ref: float = 0.12
    max_shock_g_ref: float = 4.0
    max_vibration_g_ref: float = 1.2
    max_lid_open_cum_sec_ref: float = 300.0

    low_max: float = 25.0
    moderate_max: float = 50.0
    high_max: float = 75.0


TRI_CONFIG = TRIConfig()


# ---------------------------------------------------------------------------
# ML Pipeline Configuration
# ---------------------------------------------------------------------------
TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15

FORBIDDEN_MODEL_COLUMNS: List[str] = [
    "transport_id",
    "timestamp",
    "scenario_type",
    "TRI",
    "preservation_risk",
    "system_risk",
    "risk_level",
    "anomaly_label",
    "anomaly_type",
    "anomaly_within_15min",
    "actual_duration_min",
    "simulation_time_window_status",
    "temperature_excursion_minutes",
    "cumulative_temp_exposure_degree_hours",
    "reference_time_remaining_min",
]

RISK_LEVEL_CLASSES: List[str] = ["Low", "Moderate", "High", "Critical"]

# Directory paths (relative to project root)
DATA_GENERATED_DIR: str = str(PROJECT_ROOT / "data" / "generated")
DATA_SAMPLE_DIR: str = str(PROJECT_ROOT / "data" / "sample")
MODELS_DIR: str = str(PROJECT_ROOT / "models")
RISK_MODELS_DIR: str = str(PROJECT_ROOT / "models" / "risk_classifier")
ANOMALY_MODELS_DIR: str = str(PROJECT_ROOT / "models" / "anomaly_classifier")
REPORTS_DIR: str = str(PROJECT_ROOT / "reports")
REPORTS_OTHER_DIR: str = str(PROJECT_ROOT / "reports" / "other_relevant_reports")


def validate_config() -> None:
    """Validate configuration invariants at startup."""
    env_sum = sum(p.probability for p in ENVIRONMENT_PROFILES.values())
    if abs(env_sum - 1.0) > 1e-6:
        raise ValueError(f"Environment profile probabilities must sum to 1.0, got {env_sum}")

    scen_sum = sum(SCENARIO_PROBABILITIES.values())
    if abs(scen_sum - 1.0) > 1e-6:
        raise ValueError(f"Scenario probabilities must sum to 1.0, got {scen_sum}")

    pres_sum = (
        TRI_CONFIG.pres_temp_exposure_weight
        + TRI_CONFIG.pres_cit_weight
        + TRI_CONFIG.pres_temp_trend_weight
        + TRI_CONFIG.pres_cooling_perf_weight
    )
    if abs(pres_sum - 1.0) > 1e-6:
        raise ValueError(f"Preservation risk weights must sum to 1.0, got {pres_sum}")

    sys_sum = (
        TRI_CONFIG.sys_shock_weight
        + TRI_CONFIG.sys_vibration_weight
        + TRI_CONFIG.sys_lid_weight
        + TRI_CONFIG.sys_battery_weight
        + TRI_CONFIG.sys_sensor_reliability_weight
    )
    if abs(sys_sum - 1.0) > 1e-6:
        raise ValueError(f"System risk weights must sum to 1.0, got {sys_sum}")

    blend_sum = TRI_CONFIG.preservation_weight + TRI_CONFIG.system_weight
    if abs(blend_sum - 1.0) > 1e-6:
        raise ValueError(f"TRI blend weights must sum to 1.0, got {blend_sum}")


validate_config()
