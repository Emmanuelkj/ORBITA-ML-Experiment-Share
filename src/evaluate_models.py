"""
Model evaluation utilities for ORBITA ML models.

Computes classification metrics (accuracy, macro/weighted precision, recall,
F1-score, classification report, and confusion matrix) and supports both
displaying saved evaluation_metrics.json and verifying predictions directly
using saved .joblib artifacts against the held-out test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config


def evaluate_predictions(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: List[Any],
    target_names: List[str],
    task_name: str,
    model_name: str,
    split_name: str = "test",
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics for one model and task."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )

    return {
        "task": task_name,
        "model": model_name,
        "split": split_name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "weighted_f1": round(f1_weighted, 4),
        "labels": [str(x) for x in target_names],
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def build_comparison_dataframe(metrics_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create a tidy summary DataFrame comparing Random Forest and XGBoost."""
    rows = []
    for m in metrics_list:
        rows.append(
            {
                "task": m["task"],
                "model": m["model"],
                "split": m["split"],
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
            }
        )
    return pd.DataFrame(rows)


def print_evaluation_summary(metrics_list: List[Dict[str, Any]]) -> None:
    """Print readable evaluation reports to stdout."""
    print("\n=== ORBITA ML Evaluation Summary (Synthetic Engineering Targets) ===")
    df = build_comparison_dataframe(metrics_list)
    print(df.to_string(index=False))
    for m in metrics_list:
        if m["split"] == "test":
            print(f"\n--- {m['task']} | {m['model']} (Test Set) ---")
            print(m["classification_report_text"])
            print("Confusion Matrix:", m["confusion_matrix"])


def verify_saved_models_on_test_split(
    dataset_path: str | Path = Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv",
    models_dir: str | Path = config.MODELS_DIR,
) -> List[Dict[str, Any]]:
    """Load saved .joblib models and re-evaluate on the exact saved test journey split."""
    from train_models import add_causal_domain_features

    models_path = Path(models_dir)
    with open(models_path / "split_info.json", "r", encoding="utf-8") as f:
        split_info = json.load(f)
    with open(models_path / "feature_names.json", "r", encoding="utf-8") as f:
        feat_meta = json.load(f)

    feature_cols = feat_meta["raw_numeric_features"] + feat_meta["raw_categorical_features"]
    test_ids = set(split_info["test_ids"])

    resolved_ds = config.resolve_dataset_path(dataset_path)
    df = pd.read_csv(resolved_ds)
    test_df = df[df["transport_id"].isin(test_ids)].reset_index(drop=True)
    for col in test_df.columns:
        if pd.api.types.is_bool_dtype(test_df[col]):
            test_df[col] = test_df[col].astype(int)
    test_df = add_causal_domain_features(test_df)

    rf_risk_pipe = joblib.load(models_path / "risk_classifier" / "rf_risk_level.joblib")
    xgb_risk_pipe = joblib.load(models_path / "risk_classifier" / "xgb_risk_level.joblib")
    rf_anom_pipe = joblib.load(models_path / "anomaly_classifier" / "rf_anomaly.joblib")
    xgb_anom_pipe = joblib.load(models_path / "anomaly_classifier" / "xgb_anomaly.joblib")

    X_test_proc = rf_risk_pipe["preprocessor"].transform(test_df[feature_cols])
    le = rf_risk_pipe["label_encoder"]
    y_test_risk = le.transform(test_df["risk_level"].to_numpy())
    risk_ids = list(range(len(le.classes_)))
    risk_names = list(le.classes_)

    y_test_anom = test_df["anomaly_label"].to_numpy(dtype=int)

    results = [
        evaluate_predictions(
            y_test_risk,
            rf_risk_pipe["model"].predict(X_test_proc),
            risk_ids,
            risk_names,
            "risk_level",
            "Random Forest",
            "test",
        ),
        evaluate_predictions(
            y_test_risk,
            xgb_risk_pipe["model"].predict(X_test_proc),
            risk_ids,
            risk_names,
            "risk_level",
            "XGBoost",
            "test",
        ),
        evaluate_predictions(
            y_test_anom,
            rf_anom_pipe["model"].predict(X_test_proc),
            [0, 1],
            ["Normal (0)", "Anomaly (1)"],
            "anomaly_label",
            "Random Forest",
            "test",
        ),
        evaluate_predictions(
            y_test_anom,
            xgb_anom_pipe["model"].predict(X_test_proc),
            [0, 1],
            ["Normal (0)", "Anomaly (1)"],
            "anomaly_label",
            "XGBoost",
            "test",
        ),
    ]
    return results


def main() -> None:
    """Display saved evaluation metrics or verify loaded .joblib models directly on test split."""
    parser = argparse.ArgumentParser(description="Evaluate ORBITA saved ML models")
    parser.add_argument(
        "--verify-live",
        action="store_true",
        help="Load saved .joblib models and re-run inference on the saved test journey split",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv"),
    )
    args = parser.parse_args()

    if args.verify_live:
        results = verify_saved_models_on_test_split(dataset_path=args.dataset)
        print_evaluation_summary(results)
        return

    metrics_path = Path(config.MODELS_DIR) / "evaluation_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run 'python src/train_models.py' first."
        )
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics_list = data.get("results", [])
    print_evaluation_summary(metrics_list)

    reports_dir = Path(config.REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comp_df = build_comparison_dataframe(metrics_list)
    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
