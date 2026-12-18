"""
Dataset quality and ML-readiness audit script for ORBITA.

Supports both raw .csv and compressed .csv.gz files automatically.

Usage:
    python src/audit.py
    python src/audit.py --data-dir data/sample
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from risk_engine import classify_tri
from train_models import (
    build_preprocessor,
    get_feature_columns,
    grouped_train_val_test_split,
)


def run_audit(data_dir: str | Path = config.DATA_GENERATED_DIR) -> None:
    dpath = Path(data_dir)
    t0 = time.perf_counter()

    print("=== 0. FILE SIZES & LOAD PERFORMANCE ===")
    for p in sorted(dpath.iterdir()):
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  {p.name}: {p.stat().st_size:,} bytes ({size_mb:.2f} MB)")

    t_load = time.perf_counter()
    journeys = pd.read_csv(config.resolve_dataset_path(dpath / "journeys.csv"))
    sensors = pd.read_csv(config.resolve_dataset_path(dpath / "sensor_readings.csv"))
    risks = pd.read_csv(config.resolve_dataset_path(dpath / "risk_labels.csv"))
    print(f"\nLoad time (journeys+sensors+risks): {time.perf_counter() - t_load:.2f}s")

    print("\n=== 1. DATASET INTEGRITY ===")
    print("Total journeys:", len(journeys))
    print("Unique transport_id:", journeys["transport_id"].nunique())
    print("Organ distribution:", journeys["organ_type"].value_counts().to_dict())
    print("Scenario count:", journeys["scenario_type"].nunique())
    print("Environment distribution:", journeys["environment_profile"].value_counts().to_dict())
    print("Duplicate (transport_id, elapsed_minutes) in sensors:", int(sensors.duplicated(["transport_id", "elapsed_minutes"]).sum()))
    print("Duplicate (transport_id, elapsed_minutes) in risks:", int(risks.duplicated(["transport_id", "elapsed_minutes"]).sum()))

    sensors_sorted = sensors.sort_values(["transport_id", "elapsed_minutes"]).reset_index(drop=True)
    same_tid = sensors_sorted["transport_id"].eq(sensors_sorted["transport_id"].shift(1))
    bad_start = int((sensors_sorted.loc[~same_tid, "elapsed_minutes"] != 0).sum())
    bad_step = int((sensors_sorted["elapsed_minutes"].diff()[same_tid] != 1).sum())
    ts_diff_sec = pd.to_datetime(sensors_sorted["timestamp"]).diff().dt.total_seconds()
    bad_ts = int((ts_diff_sec[same_tid] != 60.0).sum())
    print(f"Timestamp continuity errors -> bad_start={bad_start}, bad_elapsed={bad_step}, bad_60s={bad_ts}")

    risks_sorted = risks.sort_values(["transport_id", "elapsed_minutes"]).reset_index(drop=True)

    def _check_w15(grp: pd.DataFrame) -> int:
        fut = grp["anomaly_label"].shift(-1, fill_value=0)
        exp = fut.iloc[::-1].rolling(window=15, min_periods=1).max().iloc[::-1].astype(int)
        exp.iloc[-1] = 0
        return int((exp.to_numpy() != grp["anomaly_within_15min"].to_numpy()).sum())

    w15_errors = sum(_check_w15(g) for _, g in risks_sorted.groupby("transport_id", sort=False))
    tri_mismatches = int((classify_tri(risks["TRI"].to_numpy()) != risks["risk_level"].to_numpy()).sum())
    print(f"anomaly_within_15min errors: {w15_errors}, Rounded TRI mismatches: {tri_mismatches}")
    print(f"TRI range: [{float(risks['TRI'].min()):.2f}, {float(risks['TRI'].max()):.2f}]")

    j_ids = set(journeys["transport_id"])
    s_ids = set(sensors["transport_id"])
    r_ids = set(risks["transport_id"])
    del sensors, sensors_sorted, risks, risks_sorted, ts_diff_sec
    gc.collect()

    combined = pd.read_csv(config.resolve_dataset_path(dpath / "combined_dataset.csv"))
    c_ids = set(combined["transport_id"])
    print(f"\ncombined_dataset shape: {combined.shape}, memory: {combined.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    print("IDs match across all 4 CSVs:", j_ids == s_ids == r_ids == c_ids, "count:", len(j_ids))

    print("\n=== 2. RISK & ANOMALY SUMMARY ===")
    for lvl in config.RISK_LEVEL_CLASSES:
        n_j = int(combined.loc[combined["risk_level"] == lvl, "transport_id"].nunique())
        n_r = int((combined["risk_level"] == lvl).sum())
        print(f"  {lvl:8s}: {n_j:4d} journeys, {n_r:7,} rows ({100.0*n_r/len(combined):.3f}%)")
    print("Anomaly count:", int(combined["anomaly_label"].sum()), f"({100.0*combined['anomaly_label'].mean():.3f}%)")

    if len(j_ids) >= 20:
        print("\n=== 3. ML READINESS & GROUPED SPLIT ===")
        train_df, val_df, test_df, split_info = grouped_train_val_test_split(
            combined, seed=config.DEFAULT_RANDOM_SEED
        )
        print("Split journeys (train/val/test):", split_info["train_journeys"], split_info["val_journeys"], split_info["test_journeys"])
        num_cols, cat_cols = get_feature_columns(combined)
        overlap = set(num_cols + cat_cols) & set(config.FORBIDDEN_MODEL_COLUMNS)
        print("Forbidden column overlap:", overlap)
        pre = build_preprocessor(num_cols, cat_cols)
        X_tr = pre.fit_transform(train_df[num_cols + cat_cols])
        X_te = pre.transform(test_df[num_cols + cat_cols])
        print(f"Preprocessed shapes -> train={X_tr.shape}, test={X_te.shape}, NaNs={int(np.isnan(X_tr).sum() + np.isnan(X_te).sum())}")

    print(f"\nAudit completed in {time.perf_counter() - t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="ORBITA Dataset & ML-Readiness Audit")
    parser.add_argument("--data-dir", type=str, default=config.DATA_GENERATED_DIR)
    args = parser.parse_args()
    run_audit(args.data_dir)


if __name__ == "__main__":
    main()
