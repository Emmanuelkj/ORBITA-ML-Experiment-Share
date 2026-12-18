# ORBITA Benchmark Comparison Guide

This guide explains how to compare an independent dataset generator or ML pipeline fairly against this shared ORBITA reference experiment.

> **Important:** Separate **dataset comparison** from **model comparison**. Comparing two models trained on different datasets confounds modeling differences with label/feature distribution differences.

---

## 1. Fair Model Comparison Protocol (Same Dataset & Same Test Split)

To evaluate your models fairly against the baseline Random Forest and XGBoost results in `reports/model_comparison.csv`:

1. **Use the exact shared dataset:** `data/generated/combined_dataset.csv.gz` (or regenerate with identical code using `python src/generate_dataset.py --journeys 1000 --seed 42`).
2. **Use the exact journey-level split:** Load `models/split_info.json` and assign rows by `transport_id` (`700` `train_ids`, `150` `val_ids`, `150` `test_ids`). Never split by rows and never oversample `val_ids` or `test_ids`.
3. **Respect forbidden columns:** Exclude all `15` columns in `models/feature_names.json` (`excluded_forbidden_columns`), including `TRI`, `preservation_risk`, `system_risk`, `risk_level`, `anomaly_label`, `anomaly_type`, `anomaly_within_15min`, `scenario_type`, `actual_duration_min`, etc.
4. **Verify baseline live on your machine first:**
   ```powershell
   python src/evaluate_models.py --verify-live
   ```

---

## 2. Metrics to Compare Side-by-Side

Report every metric on the **held-out test split (`150` journeys, `147,044` rows)** and optionally on validation:

### A. Dataset Comparison (If Comparing Two Simulators)
- Total journeys (`1,000`) and total rows (`942,875`).
- Organ-wise journey counts (`Kidney: 350, Liver: 300, Heart: 200, Lungs: 150`).
- Scenario coverage (all `12` scenarios represented, percentages matching configured probabilities).
- Risk-level row & journey distribution (`Low / Moderate / High / Critical`).
- **Critical journey count and diversity** (organ, scenario, and environment diversity — note that this baseline has only `16` Critical journeys total and `1` in test: `ORB-0452`).
- Train / validation / test journey counts and class balance per split.

### B. ML Model Comparison (Both `risk_level` and `anomaly_label`)
- **Accuracy** and **Weighted F1** (overall fit; note `Low` is `93.2%` of rows).
- **Macro F1**, **Macro Precision**, and **Macro Recall** (sensitive to minority classes `High` and `Critical`).
- **Per-class precision and recall** (especially `Moderate`, `High`, and **`Critical` recall**).
- **Confusion matrices** (`[Critical, High, Low, Moderate]` for `risk_level`; `[Normal (0), Anomaly (1)]` for `anomaly_label`).
- **False-positive rate (FPR)** on `anomaly_label` (`FP / (FP + TN)` — baseline test FPR is `0.0000` for Random Forest and `318 / 131,848 = 0.0024` for XGBoost).
- **Training time and inference latency** (e.g., wall-clock time to fit on `662,358` rows and score `147,044` test rows).

---

## 3. Known Baseline Caveats to Account For

1. **`Critical` class test fragility:** Because only `ORB-0452` (`87` rows) reaches `Critical` in `test_ids`, any model scoring `0` vs `1` on `ORB-0452` shifts `risk_level` Macro F1 by ~`0.20+` while barely changing overall accuracy (`0.06%` of test rows).
2. **`anomaly_label` determinism:** `anomaly_label` reflects active threshold rules on current sensor readings (`temp`, `shock`, `vibration`, `battery`, `lid_open`, `sensor_fault`, `gps_status`, `network_status`, `stop_event`). High accuracy (`99.7%–100%`) indicates faithful rule reproduction from observable sensors; for genuine forecasting comparisons, evaluate on `anomaly_within_15min` instead.
3. **No clinical claims:** All metrics evaluate synthetic engineering targets only.
