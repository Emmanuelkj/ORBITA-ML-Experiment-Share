"""End-to-end tests for dataset generation, grouped splitting, and ML pipeline."""

from pathlib import Path
import pandas as pd

import config
from generate_dataset import generate_dataset
from train_models import get_feature_columns, grouped_train_val_test_split, train_and_evaluate


def test_end_to_end_generation_and_ml_pipeline(tmp_path: Path):
    data_dir = tmp_path / "generated"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    # Generate a 24-journey test dataset (enough for all 12 scenarios + grouped split)
    summary = generate_dataset(num_journeys=24, seed=42, output_dir=data_dir)
    assert summary["num_journeys"] == 24

    expected_files = [
        "journeys.csv",
        "sensor_readings.csv",
        "risk_labels.csv",
        "combined_dataset.csv",
        "generation_summary.json",
        "scenario_summary.csv",
        "organ_summary.csv",
    ]
    for fname in expected_files:
        assert (data_dir / fname).exists(), f"Missing generated file: {fname}"

    combined_df = pd.read_csv(data_dir / "combined_dataset.csv")
    assert len(combined_df) == summary["num_rows"]

    # Verify stored TRI and risk_level match exactly with zero rounding mismatch
    from risk_engine import classify_tri
    assert (classify_tri(combined_df["TRI"].to_numpy()) == combined_df["risk_level"].to_numpy()).all()

    # Verify causal feature engineering does not leak future observations
    from feature_engineering import engineer_features_for_journey
    first_tid = combined_df["transport_id"].iloc[0]
    sensor_df = pd.read_csv(data_dir / "sensor_readings.csv")
    j_df = sensor_df[sensor_df["transport_id"] == first_tid].sort_values("elapsed_minutes").reset_index(drop=True)
    feat_orig = engineer_features_for_journey(j_df)
    j_mod = j_df.copy()
    cutoff = len(j_mod) // 2
    j_mod.loc[cutoff:, "temperature_internal_1"] = 25.0
    j_mod.loc[cutoff:, "shock_peak_g"] = 9.0
    feat_mod = engineer_features_for_journey(j_mod)
    pd.testing.assert_frame_equal(feat_orig.iloc[:cutoff], feat_mod.iloc[:cutoff])

    # Verify forbidden columns are excluded from model features
    num_cols, cat_cols = get_feature_columns(combined_df)
    all_feat = set(num_cols + cat_cols)
    assert all_feat.isdisjoint(set(config.FORBIDDEN_MODEL_COLUMNS))

    # Verify grouped split prevents journey-level leakage
    train_df, val_df, test_df, split_info = grouped_train_val_test_split(combined_df, seed=42)
    train_ids = set(train_df["transport_id"])
    val_ids = set(val_df["transport_id"])
    test_ids = set(test_df["transport_id"])
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert split_info["total_journeys"] == 24

    # Train both Random Forest and XGBoost and verify evaluation outputs
    eval_payload = train_and_evaluate(
        dataset_path=data_dir / "combined_dataset.csv",
        models_dir=models_dir,
        reports_dir=reports_dir,
        seed=42,
    )
    assert (models_dir / "risk_classifier" / "rf_risk_level.joblib").exists()
    assert (models_dir / "risk_classifier" / "xgb_risk_level.joblib").exists()
    assert (models_dir / "risk_classifier" / "preprocessor.joblib").exists()
    assert (models_dir / "risk_classifier" / "label_encoder.joblib").exists()
    assert (models_dir / "anomaly_classifier" / "rf_anomaly.joblib").exists()
    assert (models_dir / "anomaly_classifier" / "xgb_anomaly.joblib").exists()
    assert (models_dir / "anomaly_classifier" / "preprocessor.joblib").exists()
    assert (models_dir / "evaluation_metrics.json").exists()
    assert (reports_dir / "model_comparison.csv").exists()

    test_results = [r for r in eval_payload["results"] if r["split"] == "test"]
    assert len(test_results) == 4
    for r in test_results:
        assert 0.0 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["macro_f1"] <= 1.0
