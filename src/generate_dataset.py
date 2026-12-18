"""
CLI dataset generator for ORBITA.

Generates synthetic organ transport journeys, minute-by-minute sensor readings,
rule-based TRI and anomaly labels, engineered features, and summary statistics
under data/generated/.

Usage:
    python generate_dataset.py --journeys 10 --seed 42
    python generate_dataset.py --journeys 1000 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

import config
from feature_engineering import build_engineered_features
from risk_engine import compute_all_risk_labels
from simulator import generate_journey_specs, simulate_all_journeys


def _build_summaries(
    journeys_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    combined_df: pd.DataFrame,
) -> tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute generation_summary.json, scenario_summary.csv, and organ_summary.csv."""
    missing_counts = {
        col: int(sensor_df[col].isna().sum())
        for col in [
            "temperature_internal_1",
            "temperature_internal_2",
            "latitude",
            "longitude",
        ]
    }

    t_int_combined = pd.concat(
        [sensor_df["temperature_internal_1"], sensor_df["temperature_internal_2"]],
        ignore_index=True,
    ).dropna()

    summary_json: Dict[str, Any] = {
        "disclaimer": (
            "Synthetic engineering dataset for ORBITA prototype evaluation. "
            "Not clinically validated and does not predict clinical transplant outcomes."
        ),
        "num_journeys": int(len(journeys_df)),
        "num_rows": int(len(combined_df)),
        "organ_distribution": journeys_df["organ_type"].value_counts().to_dict(),
        "scenario_distribution": journeys_df["scenario_type"].value_counts().to_dict(),
        "environment_profile_distribution": (
            journeys_df["environment_profile"].value_counts().to_dict()
        ),
        "risk_level_distribution": risk_df["risk_level"].value_counts().to_dict(),
        "anomaly_label_distribution": {
            str(k): int(v) for k, v in risk_df["anomaly_label"].value_counts().to_dict().items()
        },
        "anomaly_type_distribution": risk_df["anomaly_type"].value_counts().to_dict(),
        "temperature_statistics": {
            "internal_mean_c": round(float(t_int_combined.mean()), 3),
            "internal_std_c": round(float(t_int_combined.std()), 3),
            "internal_min_c": round(float(t_int_combined.min()), 3),
            "internal_max_c": round(float(t_int_combined.max()), 3),
            "external_mean_c": round(float(sensor_df["temperature_external"].mean()), 3),
            "external_min_c": round(float(sensor_df["temperature_external"].min()), 3),
            "external_max_c": round(float(sensor_df["temperature_external"].max()), 3),
        },
        "battery_statistics": {
            "mean_pct": round(float(sensor_df["battery_percentage"].mean()), 3),
            "min_pct": round(float(sensor_df["battery_percentage"].min()), 3),
            "max_pct": round(float(sensor_df["battery_percentage"].max()), 3),
        },
        "tri_statistics": {
            "mean": round(float(risk_df["TRI"].mean()), 3),
            "std": round(float(risk_df["TRI"].std()), 3),
            "min": round(float(risk_df["TRI"].min()), 3),
            "max": round(float(risk_df["TRI"].max()), 3),
        },
        "missing_sensor_readings": missing_counts,
    }

    # Scenario summary
    scenario_summary = (
        combined_df.groupby("scenario_type", as_index=False)
        .agg(
            journeys=("transport_id", "nunique"),
            rows=("transport_id", "count"),
            mean_temp_internal_c=("temp_internal_mean", "mean"),
            max_temp_internal_c=("temp_internal_mean", "max"),
            mean_shock_peak_g=("shock_peak_g", "mean"),
            mean_battery_pct=("battery_percentage", "mean"),
            mean_tri=("TRI", "mean"),
            max_tri=("TRI", "max"),
            anomaly_rate=("anomaly_label", "mean"),
        )
        .sort_values("journeys", ascending=False)
    )
    for col in [
        "mean_temp_internal_c",
        "max_temp_internal_c",
        "mean_shock_peak_g",
        "mean_battery_pct",
        "mean_tri",
        "max_tri",
        "anomaly_rate",
    ]:
        scenario_summary[col] = scenario_summary[col].round(4)

    # Organ summary
    organ_summary = (
        combined_df.groupby("organ_type", as_index=False)
        .agg(
            journeys=("transport_id", "nunique"),
            rows=("transport_id", "count"),
            mean_actual_duration_min=("actual_duration_min", "mean"),
            mean_temp_internal_c=("temp_internal_mean", "mean"),
            mean_tri=("TRI", "mean"),
            anomaly_rate=("anomaly_label", "mean"),
        )
        .sort_values("journeys", ascending=False)
    )
    for col in ["mean_actual_duration_min", "mean_temp_internal_c", "mean_tri", "anomaly_rate"]:
        organ_summary[col] = organ_summary[col].round(4)

    return summary_json, scenario_summary, organ_summary


def generate_dataset(
    num_journeys: int = config.DEFAULT_NUM_JOURNEYS,
    seed: int = config.DEFAULT_RANDOM_SEED,
    output_dir: str | Path = config.DATA_GENERATED_DIR,
) -> Dict[str, Any]:
    """Run full synthetic dataset generation pipeline and write all artifacts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    specs = generate_journey_specs(num_journeys=num_journeys, seed=seed)
    journeys_df, sensor_df = simulate_all_journeys(specs, seed=seed)
    risk_df = compute_all_risk_labels(sensor_df)
    features_df = build_engineered_features(sensor_df)

    # Merge journey metadata, sensor readings, engineered features, and risk labels
    # Avoid duplicate columns on merge
    journey_meta_cols = [
        c
        for c in journeys_df.columns
        if c not in ("organ_type", "preservation_solution")
    ]
    risk_cols = [
        c
        for c in risk_df.columns
        if c not in ("timestamp",)
    ]

    sensor_with_feat = pd.concat([sensor_df, features_df], axis=1)
    combined_df = sensor_with_feat.merge(
        journeys_df[journey_meta_cols], on="transport_id", how="left"
    )
    combined_df = combined_df.merge(
        risk_df[risk_cols], on=["transport_id", "elapsed_minutes"], how="left"
    )

    summary_json, scenario_summary, organ_summary = _build_summaries(
        journeys_df, sensor_df, risk_df, combined_df
    )

    # Save required CSV and JSON files
    journeys_df.to_csv(out_path / "journeys.csv", index=False)
    sensor_df.to_csv(out_path / "sensor_readings.csv", index=False)
    risk_df.to_csv(out_path / "risk_labels.csv", index=False)
    combined_df.to_csv(out_path / "combined_dataset.csv", index=False)
    scenario_summary.to_csv(out_path / "scenario_summary.csv", index=False)
    organ_summary.to_csv(out_path / "organ_summary.csv", index=False)
    with open(out_path / "generation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ORBITA Synthetic Organ Transport Dataset Generator"
    )
    parser.add_argument(
        "--journeys",
        type=int,
        default=config.DEFAULT_NUM_JOURNEYS,
        help="Number of synthetic journeys to generate (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_RANDOM_SEED,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.DATA_GENERATED_DIR,
        help="Output directory for generated dataset files",
    )
    args = parser.parse_args()

    summary = generate_dataset(
        num_journeys=args.journeys,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(
        f"Generated {summary['num_journeys']} journeys "
        f"({summary['num_rows']} rows) in '{args.output_dir}'."
    )
    print("Organ distribution:", summary["organ_distribution"])
    print("Risk-level distribution:", summary["risk_level_distribution"])
    print("Anomaly distribution:", summary["anomaly_label_distribution"])


if __name__ == "__main__":
    main()
