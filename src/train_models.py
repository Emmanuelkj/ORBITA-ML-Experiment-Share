"""
Machine-learning training pipeline for ORBITA.

Trains Random Forest and XGBoost classifiers for two synthetic engineering tasks:
  Task 1: Predict risk_level (Low, Moderate, High, Critical)
  Task 2: Predict anomaly_label (0 or 1)

Uses strict journey-level grouped splitting (by transport_id) to prevent data
leakage and excludes all forbidden, target-derived, and future-derived columns.
Note: Models learn synthetic engineering patterns and are NOT clinically validated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config
from evaluate_models import (
    build_comparison_dataframe,
    evaluate_predictions,
    print_evaluation_summary,
)


def add_causal_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add strictly causal observable domain features from existing non-leaky inputs:
      - elapsed_to_ref_ratio: elapsed_minutes / (reference_duration_hours * 60)
      - temp_excess_above_4c: max(0, temp_internal_mean - 4.0)
      - temp_excess_below_0c: max(0, 0.0 - temp_internal_mean)
    """
    out = df.copy()
    if "elapsed_minutes" in out.columns and "reference_duration_hours" in out.columns:
        out["elapsed_to_ref_ratio"] = out["elapsed_minutes"] / np.maximum(
            1.0, out["reference_duration_hours"] * 60.0
        )
    if "temp_internal_mean" in out.columns:
        out["temp_excess_above_4c"] = np.maximum(0.0, out["temp_internal_mean"] - 4.0)
        out["temp_excess_below_0c"] = np.maximum(0.0, 0.0 - out["temp_internal_mean"])
    return out


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identify valid numeric and categorical input feature columns while strictly
    excluding forbidden, target-derived, and future-derived columns.
    """
    forbidden = set(config.FORBIDDEN_MODEL_COLUMNS)
    candidate_cols = [c for c in df.columns if c not in forbidden]

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for col in candidate_cols:
        if pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def grouped_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "transport_id",
    seed: int = config.DEFAULT_RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Split dataset into ~70% train, ~15% validation, ~15% test grouped by transport_id
    so that no journey appears in more than one split.
    """
    groups = df[group_col].to_numpy()
    gss_1 = GroupShuffleSplit(
        n_splits=1,
        train_size=config.TRAIN_SPLIT_RATIO,
        random_state=seed,
    )
    train_idx, temp_idx = next(gss_1.split(df, groups=groups))

    temp_df = df.iloc[temp_idx]
    val_rel_ratio = config.VAL_SPLIT_RATIO / (config.VAL_SPLIT_RATIO + config.TEST_SPLIT_RATIO)
    gss_2 = GroupShuffleSplit(
        n_splits=1,
        train_size=val_rel_ratio,
        random_state=seed + 1,
    )
    val_sub_idx, test_sub_idx = next(gss_2.split(temp_df, groups=temp_df[group_col].to_numpy()))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = temp_df.iloc[val_sub_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_sub_idx].reset_index(drop=True)

    train_ids = set(train_df[group_col].unique())
    val_ids = set(val_df[group_col].unique())
    test_ids = set(test_df[group_col].unique())

    assert len(train_ids & val_ids) == 0, "Leakage between train and val!"
    assert len(train_ids & test_ids) == 0, "Leakage between train and test!"
    assert len(val_ids & test_ids) == 0, "Leakage between val and test!"

    split_info = {
        "split_method": "GroupShuffleSplit by transport_id",
        "random_seed": seed,
        "train_journeys": int(len(train_ids)),
        "val_journeys": int(len(val_ids)),
        "test_journeys": int(len(test_ids)),
        "total_journeys": int(len(train_ids) + len(val_ids) + len(test_ids)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
    }
    return train_df, val_df, test_df, split_info


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create preprocessing pipeline: median imputation for numerics, mode + OHE for categoricals."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def _extract_transformed_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    names = list(numeric_cols)
    if categorical_cols:
        ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        names.extend(list(ohe.get_feature_names_out(categorical_cols)))
    return [str(n) for n in names]


def train_and_evaluate(
    dataset_path: str | Path = Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv",
    models_dir: str | Path = config.MODELS_DIR,
    reports_dir: str | Path = config.REPORTS_DIR,
    seed: int = config.DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """Train Random Forest and XGBoost on both tasks, evaluate, and persist artifacts."""
    resolved_path = config.resolve_dataset_path(dataset_path)
    df = pd.read_csv(resolved_path)

    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(int)

    df = add_causal_domain_features(df)

    numeric_cols, categorical_cols = get_feature_columns(df)
    feature_cols = numeric_cols + categorical_cols

    forbidden_overlap = set(feature_cols) & set(config.FORBIDDEN_MODEL_COLUMNS)
    if forbidden_overlap:
        raise RuntimeError(f"Forbidden columns leaked into features: {forbidden_overlap}")

    train_df, val_df, test_df, split_info = grouped_train_val_test_split(df, seed=seed)

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    transformed_feature_names = _extract_transformed_feature_names(
        preprocessor, numeric_cols, categorical_cols
    )

    models_path = Path(models_dir)
    risk_dir = models_path / "risk_classifier"
    anom_dir = models_path / "anomaly_classifier"
    reports_path = Path(reports_dir)
    risk_dir.mkdir(parents=True, exist_ok=True)
    anom_dir.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    all_metrics: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # TASK 1: Multi-class classification of risk_level
    # ------------------------------------------------------------------
    le_risk = LabelEncoder()
    present_risk_classes = [c for c in config.RISK_LEVEL_CLASSES if c in set(train_df["risk_level"])]
    le_risk.fit(present_risk_classes)

    y_train_risk_raw = train_df["risk_level"].to_numpy()
    y_val_risk_raw = val_df["risk_level"].to_numpy()
    y_test_risk_raw = test_df["risk_level"].to_numpy()

    known_classes_set = set(present_risk_classes)
    val_mask_risk = np.isin(y_val_risk_raw, list(known_classes_set))
    test_mask_risk = np.isin(y_test_risk_raw, list(known_classes_set))

    y_train_risk = le_risk.transform(y_train_risk_raw)
    y_val_risk = le_risk.transform(y_val_risk_raw[val_mask_risk])
    y_test_risk = le_risk.transform(y_test_risk_raw[test_mask_risk])
    risk_label_ids = list(range(len(le_risk.classes_)))
    risk_label_names = list(le_risk.classes_)

    crit_mask_train = train_df["risk_level"] == "Critical"
    if crit_mask_train.any() and crit_mask_train.mean() < 0.01:
        crit_j_ids = train_df.loc[crit_mask_train, "transport_id"].unique()
        crit_j_df = train_df[train_df["transport_id"].isin(crit_j_ids)]
        train_risk_df = pd.concat([train_df] + [crit_j_df] * 5, ignore_index=True)
        X_train_risk_proc = preprocessor.transform(train_risk_df[feature_cols])
        y_train_risk_os = le_risk.transform(train_risk_df["risk_level"].to_numpy())
        oversample_factor = 6
    else:
        X_train_risk_proc = X_train_proc
        y_train_risk_os = y_train_risk
        oversample_factor = 1

    # 1A. Random Forest (risk_level)
    rf_risk_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=22,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_risk_clf.fit(X_train_risk_proc, y_train_risk_os)
    rf_risk_pipe = {"preprocessor": preprocessor, "model": rf_risk_clf, "label_encoder": le_risk}

    for sp_name, X_sp, y_sp, mask in [
        ("val", X_val_proc, y_val_risk, val_mask_risk),
        ("test", X_test_proc, y_test_risk, test_mask_risk),
    ]:
        preds = rf_risk_clf.predict(X_sp[mask])
        all_metrics.append(
            evaluate_predictions(
                y_sp, preds, risk_label_ids, risk_label_names, "risk_level", "Random Forest", sp_name
            )
        )

    # 1B. XGBoost (risk_level)
    xgb_risk_weights = compute_sample_weight(class_weight="balanced", y=y_train_risk_os)
    xgb_risk_clf = XGBClassifier(
        n_estimators=240,
        max_depth=7,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        max_delta_step=1,
        objective="multi:softprob" if len(risk_label_ids) > 2 else "binary:logistic",
        eval_metric="mlogloss" if len(risk_label_ids) > 2 else "logloss",
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )
    xgb_risk_clf.fit(
        X_train_risk_proc,
        y_train_risk_os,
        sample_weight=xgb_risk_weights,
        verbose=False,
    )
    xgb_risk_pipe = {"preprocessor": preprocessor, "model": xgb_risk_clf, "label_encoder": le_risk}

    for sp_name, X_sp, y_sp, mask in [
        ("val", X_val_proc, y_val_risk, val_mask_risk),
        ("test", X_test_proc, y_test_risk, test_mask_risk),
    ]:
        preds = xgb_risk_clf.predict(X_sp[mask])
        all_metrics.append(
            evaluate_predictions(
                y_sp, preds, risk_label_ids, risk_label_names, "risk_level", "XGBoost", sp_name
            )
        )

    # ------------------------------------------------------------------
    # TASK 2: Binary classification of anomaly_label (0 or 1)
    # ------------------------------------------------------------------
    y_train_anom = train_df["anomaly_label"].to_numpy(dtype=int)
    y_val_anom = val_df["anomaly_label"].to_numpy(dtype=int)
    y_test_anom = test_df["anomaly_label"].to_numpy(dtype=int)
    anom_label_ids = [0, 1]
    anom_label_names = ["Normal (0)", "Anomaly (1)"]

    # 2A. Random Forest (anomaly_label)
    rf_anom_clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=18,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_anom_clf.fit(X_train_proc, y_train_anom)
    rf_anom_pipe = {"preprocessor": preprocessor, "model": rf_anom_clf}

    for sp_name, X_sp, y_sp in [
        ("val", X_val_proc, y_val_anom),
        ("test", X_test_proc, y_test_anom),
    ]:
        preds = rf_anom_clf.predict(X_sp)
        all_metrics.append(
            evaluate_predictions(
                y_sp, preds, anom_label_ids, anom_label_names, "anomaly_label", "Random Forest", sp_name
            )
        )

    # 2B. XGBoost (anomaly_label)
    n_pos = int(np.sum(y_train_anom == 1))
    n_neg = int(np.sum(y_train_anom == 0))
    scale_pos = float(n_neg / max(1, n_pos))

    xgb_anom_clf = XGBClassifier(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=20,
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )
    xgb_anom_clf.fit(
        X_train_proc,
        y_train_anom,
        eval_set=[(X_val_proc, y_val_anom)],
        verbose=False,
    )
    xgb_anom_pipe = {"preprocessor": preprocessor, "model": xgb_anom_clf}

    for sp_name, X_sp, y_sp in [
        ("val", X_val_proc, y_val_anom),
        ("test", X_test_proc, y_test_anom),
    ]:
        preds = xgb_anom_clf.predict(X_sp)
        all_metrics.append(
            evaluate_predictions(
                y_sp, preds, anom_label_ids, anom_label_names, "anomaly_label", "XGBoost", sp_name
            )
        )

    # ------------------------------------------------------------------
    # Save models, preprocessors, feature metadata, configurations, metrics
    # ------------------------------------------------------------------
    joblib.dump(rf_risk_pipe, risk_dir / "rf_risk_level.joblib")
    joblib.dump(xgb_risk_pipe, risk_dir / "xgb_risk_level.joblib")
    joblib.dump(preprocessor, risk_dir / "preprocessor.joblib")
    joblib.dump(le_risk, risk_dir / "label_encoder.joblib")

    joblib.dump(rf_anom_pipe, anom_dir / "rf_anomaly.joblib")
    joblib.dump(xgb_anom_pipe, anom_dir / "xgb_anomaly.joblib")
    joblib.dump(preprocessor, anom_dir / "preprocessor.joblib")

    with open(models_path / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "raw_numeric_features": numeric_cols,
                "raw_categorical_features": categorical_cols,
                "transformed_feature_names": transformed_feature_names,
                "excluded_forbidden_columns": config.FORBIDDEN_MODEL_COLUMNS,
            },
            f,
            indent=2,
        )

    model_cfg = {
        "disclaimer": (
            "Models are trained on synthetic ORBITA engineering labels. "
            "They are NOT clinically validated."
        ),
        "random_seed": seed,
        "random_forest": {
            "n_estimators": 200,
            "max_depth": 22,
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
            "critical_journey_oversample_factor": oversample_factor,
        },
        "xgboost": {
            "n_estimators": 240,
            "max_depth": 7,
            "learning_rate": 0.07,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "max_delta_step": 1,
            "critical_journey_oversample_factor": oversample_factor,
            "anomaly_scale_pos_weight": round(scale_pos, 4),
        },
    }
    with open(models_path / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)

    with open(models_path / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    eval_payload = {
        "disclaimer": model_cfg["disclaimer"],
        "split_summary": {
            k: v
            for k, v in split_info.items()
            if k not in ("train_ids", "val_ids", "test_ids")
        },
        "results": all_metrics,
    }
    with open(models_path / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    comp_df = build_comparison_dataframe(all_metrics)
    comp_df.to_csv(reports_path / "model_comparison.csv", index=False)

    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ORBITA Random Forest & XGBoost models")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv"),
        help="Path to combined_dataset.csv (or .csv.gz)",
    )
    parser.add_argument("--seed", type=int, default=config.DEFAULT_RANDOM_SEED)
    args = parser.parse_args()

    payload = train_and_evaluate(dataset_path=args.dataset, seed=args.seed)
    print("Split Summary:", payload["split_summary"])
    print_evaluation_summary(payload["results"])


if __name__ == "__main__":
    main()
