"""
Matplotlib visualization suite for the ORBITA Synthetic Dataset & ML Pipeline.

Generates evaluation plots under reports/ and dataset exploratory plots under
reports/other_relevant_reports/ without depending on seaborn.

Usage:
    python src/visualize_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def plot_sample_journeys_temperature(df: pd.DataFrame, out_dir: Path) -> None:
    sample_scenarios = [
        "Normal transport",
        "Gradual cooling degradation or ice depletion",
        "Lid opening",
        "Poor initial cooling",
        "Overcooling",
        "Low battery",
    ]
    selected_ids: List[str] = []
    for scen in sample_scenarios:
        sub = df[df["scenario_type"] == scen]
        if not sub.empty:
            selected_ids.append(str(sub["transport_id"].iloc[0]))

    if not selected_ids:
        selected_ids = list(df["transport_id"].unique()[:4])

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for tid in selected_ids:
        jdf = df[df["transport_id"] == tid].sort_values("elapsed_minutes")
        scen = jdf["scenario_type"].iloc[0]
        ax.plot(
            jdf["elapsed_minutes"] / 60.0,
            jdf["temp_internal_mean"],
            label=f"{tid}: {scen}",
            linewidth=1.5,
        )

    ax.axhspan(
        config.TARGET_TEMP_MIN_C,
        config.TARGET_TEMP_MAX_C,
        color="#4caf50",
        alpha=0.12,
        label="Target Band (0–4°C)",
    )
    ax.axhline(config.TARGET_TEMP_MAX_C, color="#d32f2f", linestyle="--", linewidth=1.0)
    ax.axhline(config.TARGET_TEMP_MIN_C, color="#1976d2", linestyle="--", linewidth=1.0)
    ax.set_title("Sample Synthetic Journeys: Internal Temperature Over Time")
    ax.set_xlabel("Elapsed Time (hours)")
    ax.set_ylabel("Mean Internal Temperature (°C)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "temp_sample_journeys.png")
    plt.close(fig)


def plot_temp_by_organ(df: pd.DataFrame, out_dir: Path) -> None:
    organs = [o for o in config.ORGAN_NAMES if o in set(df["organ_type"])]
    data = [df.loc[df["organ_type"] == o, "temp_internal_mean"].dropna().to_numpy() for o in organs]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.boxplot(data, tick_labels=organs, showfliers=False)
    ax.axhspan(0.0, 4.0, color="#4caf50", alpha=0.12, label="0–4°C Target")
    ax.set_title("Internal Temperature Distribution by Organ Type (Synthetic)")
    ax.set_ylabel("Mean Internal Temperature (°C)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "temp_by_organ.png")
    plt.close(fig)


def plot_temp_by_scenario(df: pd.DataFrame, out_dir: Path) -> None:
    scenarios = sorted(df["scenario_type"].unique())
    data = [
        df.loc[df["scenario_type"] == s, "temp_internal_mean"].dropna().to_numpy()
        for s in scenarios
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(data, tick_labels=scenarios, showfliers=False, orientation="horizontal")
    ax.axvspan(0.0, 4.0, color="#4caf50", alpha=0.12, label="0–4°C Target")
    ax.set_title("Internal Temperature Distribution by Transport Scenario (Synthetic)")
    ax.set_xlabel("Mean Internal Temperature (°C)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "temp_by_scenario.png")
    plt.close(fig)


def plot_battery_depletion(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for scen, color in [
        ("Normal transport", "#1976d2"),
        ("Low battery", "#d32f2f"),
        ("Traffic delay", "#f57c00"),
    ]:
        sub = df[df["scenario_type"] == scen]
        if sub.empty:
            continue
        for tid in sub["transport_id"].unique()[:4]:
            jdf = sub[sub["transport_id"] == tid].sort_values("elapsed_minutes")
            ax.plot(
                jdf["elapsed_minutes"] / 60.0,
                jdf["battery_percentage"],
                color=color,
                alpha=0.35,
                linewidth=1.0,
            )
        mean_curve = (
            sub.assign(hour_bin=(sub["elapsed_minutes"] // 15) * 0.25)
            .groupby("hour_bin")["battery_percentage"]
            .mean()
        )
        ax.plot(
            mean_curve.index,
            mean_curve.values,
            color=color,
            linewidth=2.2,
            label=f"{scen} (mean)",
        )

    ax.axhline(
        config.ANOMALY_THRESHOLDS.low_battery_pct,
        color="#b71c1c",
        linestyle="--",
        linewidth=1.0,
        label=f"Low Battery Threshold ({config.ANOMALY_THRESHOLDS.low_battery_pct:.0f}%)",
    )
    ax.set_title("Battery Depletion Over Time by Scenario (Synthetic)")
    ax.set_xlabel("Elapsed Time (hours)")
    ax.set_ylabel("Battery Percentage (%)")
    ax.set_ylim(-2, 105)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "battery_depletion.png")
    plt.close(fig)


def plot_shock_and_vibration(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    axes[0].hist(df["shock_peak_g"].dropna(), bins=40, color="#1976d2", edgecolor="white", alpha=0.85)
    axes[0].axvline(
        config.ANOMALY_THRESHOLDS.shock_excessive_g,
        color="#d32f2f",
        linestyle="--",
        label=f"Excessive >= {config.ANOMALY_THRESHOLDS.shock_excessive_g}g",
    )
    axes[0].set_title("Peak Shock Distribution (1-min Aggregate)")
    axes[0].set_xlabel("shock_peak_g (g)")
    axes[0].set_ylabel("Count")
    axes[0].set_yscale("log")
    axes[0].legend()

    axes[1].hist(df["vibration_rms_g"].dropna(), bins=40, color="#00796b", edgecolor="white", alpha=0.85)
    axes[1].axvline(
        config.ANOMALY_THRESHOLDS.vibration_excessive_g,
        color="#d32f2f",
        linestyle="--",
        label=f"Excessive >= {config.ANOMALY_THRESHOLDS.vibration_excessive_g}g",
    )
    axes[1].set_title("Vibration RMS Distribution (1-min Aggregate)")
    axes[1].set_xlabel("vibration_rms_g (g)")
    axes[1].set_ylabel("Count")
    axes[1].set_yscale("log")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "shock_vibration_distributions.png")
    plt.close(fig)


def plot_tri_and_risk_categories(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(df["TRI"].dropna(), bins=40, color="#5e35b1", edgecolor="white", alpha=0.85)
    for cutoff, label in [(25, "Low/Mod (25)"), (50, "Mod/High (50)"), (75, "High/Crit (75)")]:
        ax.axvline(cutoff, color="#d32f2f", linestyle="--", linewidth=1.1, label=label)
    ax.set_title("Rule-Based Transport Risk Index (TRI) Distribution")
    ax.set_xlabel("TRI (0–100)")
    ax.set_ylabel("Observation Count")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "tri_distribution.png")
    plt.close(fig)

    counts = df["risk_level"].value_counts()
    ordered_cats = [c for c in config.RISK_LEVEL_CLASSES if c in counts.index]
    vals = [int(counts[c]) for c in ordered_cats]
    colors = ["#43a047", "#fbc02d", "#fb8c00", "#e53935"][: len(ordered_cats)]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(ordered_cats, vals, color=colors, edgecolor="black", alpha=0.88)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Risk Level Distribution Across All Minute Observations")
    ax.set_ylabel("Observation Count")
    fig.tight_layout()
    fig.savefig(out_dir / "risk_category_distribution.png")
    plt.close(fig)


def plot_anomaly_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    lbl_counts = df["anomaly_label"].value_counts().sort_index()
    lbl_names = ["Normal (0)" if k == 0 else "Anomaly (1)" for k in lbl_counts.index]
    bars = axes[0].bar(lbl_names, lbl_counts.values, color=["#4caf50", "#e53935"], alpha=0.88)
    for bar, v in zip(bars, lbl_counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{int(v):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title("Anomaly vs Normal Observations")
    axes[0].set_ylabel("Observation Count")

    anom_only = df[df["anomaly_label"] == 1]["anomaly_type"].value_counts().sort_values()
    if not anom_only.empty:
        axes[1].barh(anom_only.index, anom_only.values, color="#fb8c00", alpha=0.88)
        axes[1].set_title("Breakdown of Simulated Anomaly Types")
        axes[1].set_xlabel("Observation Count")
    else:
        axes[1].text(0.5, 0.5, "No anomalies present", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_dir / "anomaly_distribution.png")
    plt.close(fig)


def plot_model_evaluations(eval_json_path: Path, out_dir: Path) -> None:
    if not eval_json_path.exists():
        print(f"Skipping ML plots: {eval_json_path} not found.")
        return

    with open(eval_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    test_results: List[Dict[str, Any]] = [
        r for r in payload.get("results", []) if r.get("split") == "test"
    ]
    if not test_results:
        return

    metrics_keys = ["accuracy", "precision_macro", "recall_macro", "macro_f1"]
    metric_labels = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "Macro F1"]
    tasks = ["risk_level", "anomaly_label"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    x = np.arange(len(metrics_keys))
    width = 0.35

    for ax, task in zip(axes, tasks):
        rf_res = next((r for r in test_results if r["task"] == task and r["model"] == "Random Forest"), None)
        xgb_res = next((r for r in test_results if r["task"] == task and r["model"] == "XGBoost"), None)
        if rf_res and xgb_res:
            rf_vals = [rf_res[k] for k in metrics_keys]
            xgb_vals = [xgb_res[k] for k in metrics_keys]
            b1 = ax.bar(x - width / 2, rf_vals, width, label="Random Forest", color="#1976d2")
            b2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost", color="#ff7043")
            for bar in list(b1) + list(b2):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_title(f"Test Performance: {task}")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, rotation=15)
        ax.set_ylim(0, 1.12)
        ax.legend(loc="lower right")

    fig.suptitle("Random Forest vs XGBoost (Grouped Test Split, Synthetic Targets)")
    fig.tight_layout()
    fig.savefig(out_dir / "model_performance_comparison.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10))
    for i, task in enumerate(tasks):
        for j, model_name in enumerate(["Random Forest", "XGBoost"]):
            ax = axes[i, j]
            res = next(
                (r for r in test_results if r["task"] == task and r["model"] == model_name),
                None,
            )
            if not res:
                ax.axis("off")
                continue
            cm = np.array(res["confusion_matrix"], dtype=float)
            labels = res["labels"]
            im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
            ax.set_title(f"{model_name} — {task}")
            ticks = np.arange(len(labels))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")

            thresh = cm.max() / 2.0 if cm.size else 0.0
            for r_idx in range(cm.shape[0]):
                for c_idx in range(cm.shape[1]):
                    val = int(cm[r_idx, c_idx])
                    ax.text(
                        c_idx,
                        r_idx,
                        f"{val:,}",
                        ha="center",
                        va="center",
                        color="white" if cm[r_idx, c_idx] > thresh else "black",
                        fontsize=8,
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Test-Set Confusion Matrices (No Journey Leakage)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png")
    plt.close(fig)


def generate_all_visualizations(
    dataset_path: str | Path = Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv",
    eval_json_path: str | Path = Path(config.MODELS_DIR) / "evaluation_metrics.json",
    reports_dir: str | Path = config.REPORTS_DIR,
) -> List[str]:
    _setup_style()
    out_dir = Path(reports_dir)
    other_dir = out_dir / "other_relevant_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)

    resolved_ds = config.resolve_dataset_path(dataset_path)
    df = pd.read_csv(resolved_ds)

    plot_sample_journeys_temperature(df, other_dir)
    plot_temp_by_organ(df, other_dir)
    plot_temp_by_scenario(df, other_dir)
    plot_battery_depletion(df, other_dir)
    plot_shock_and_vibration(df, other_dir)
    plot_tri_and_risk_categories(df, other_dir)
    plot_anomaly_distribution(df, other_dir)
    plot_model_evaluations(Path(eval_json_path), out_dir)

    created = sorted(str(p) for p in out_dir.rglob("*.png"))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ORBITA dataset and ML visualizations")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(config.DATA_GENERATED_DIR) / "combined_dataset.csv"),
    )
    parser.add_argument(
        "--eval-json",
        type=str,
        default=str(Path(config.MODELS_DIR) / "evaluation_metrics.json"),
    )
    parser.add_argument("--reports-dir", type=str, default=config.REPORTS_DIR)
    args = parser.parse_args()

    created = generate_all_visualizations(
        dataset_path=args.dataset,
        eval_json_path=args.eval_json,
        reports_dir=args.reports_dir,
    )
    print(f"Saved {len(created)} visualizations under '{args.reports_dir}':")
    for p in created:
        print(" -", p)


if __name__ == "__main__":
    main()
