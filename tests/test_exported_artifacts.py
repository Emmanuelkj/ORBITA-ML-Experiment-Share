"""Verification tests for exported ORBITA datasets, models, and preprocessors."""

import json
from pathlib import Path
import joblib
import pandas as pd

import config
from train_models import add_causal_domain_features


def test_exported_datasets_readable():
    gen_dir = Path(config.DATA_GENERATED_DIR)
    sample_dir = Path(config.DATA_SAMPLE_DIR)

    assert (gen_dir / "journeys.csv").exists()
    assert config.resolve_dataset_path(gen_dir / "combined_dataset.csv").exists()
    assert config.resolve_dataset_path(gen_dir / "sensor_readings.csv").exists()
    assert config.resolve_dataset_path(gen_dir / "risk_labels.csv").exists()

    j_df = pd.read_csv(gen_dir / "journeys.csv")
    assert len(j_df) == 1000
    assert (sample_dir / "combined_dataset.csv").exists()


def test_exported_models_load_and_predict_on_sample():
    models_dir = Path(config.MODELS_DIR)
    sample_df = pd.read_csv(Path(config.DATA_SAMPLE_DIR) / "combined_dataset.csv").head(50)
    for col in sample_df.columns:
        if pd.api.types.is_bool_dtype(sample_df[col]):
            sample_df[col] = sample_df[col].astype(int)
    sample_df = add_causal_domain_features(sample_df)

    with open(models_dir / "feature_names.json", "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    feature_cols = feat_meta["raw_numeric_features"] + feat_meta["raw_categorical_features"]

    pre_risk = joblib.load(models_dir / "risk_classifier" / "preprocessor.joblib")
    le_risk = joblib.load(models_dir / "risk_classifier" / "label_encoder.joblib")
    rf_risk = joblib.load(models_dir / "risk_classifier" / "rf_risk_level.joblib")
    xgb_risk = joblib.load(models_dir / "risk_classifier" / "xgb_risk_level.joblib")
    rf_anom = joblib.load(models_dir / "anomaly_classifier" / "rf_anomaly.joblib")
    xgb_anom = joblib.load(models_dir / "anomaly_classifier" / "xgb_anomaly.joblib")

    X_proc = pre_risk.transform(sample_df[feature_cols])
    rf_r_pred = le_risk.inverse_transform(rf_risk["model"].predict(X_proc))
    xgb_r_pred = le_risk.inverse_transform(xgb_risk["model"].predict(X_proc))
    rf_a_pred = rf_anom["model"].predict(X_proc)
    xgb_a_pred = xgb_anom["model"].predict(X_proc)

    assert len(rf_r_pred) == 50
    assert len(xgb_r_pred) == 50
    assert set(rf_a_pred).issubset({0, 1})
    assert set(xgb_a_pred).issubset({0, 1})
