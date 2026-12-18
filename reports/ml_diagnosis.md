# ORBITA ML Pipeline Diagnosis Report

> **Engineering & Scientific Disclaimer:**  
> All labels (`risk_level`, `anomaly_label`) are synthetic engineering targets derived from rule-based formulas in `risk_engine.py`. Neither the rule-based Transport Risk Index (TRI) nor the trained Random Forest / XGBoost models are clinically validated or predict clinical transplant outcomes.

---

## 1. Root Causes of Observed Results

### A. Why Both Models Achieve `0.00` Recall on the `Critical` Risk Class (`87` Test Rows Predicted as `High`)
1. **Extreme Journey & Sample Scarcity:** Across all `1,000` journeys (`942,875` rows), only **`16` distinct journeys** (`293` rows, `0.031%` of rows) ever reach `Critical` (`TRI > 75`):
   - **Train (`700` journeys / `662,358` rows):** `12` journeys (`172` rows = `0.026%`)
   - **Validation (`150` journeys / `133,473` rows):** `3` journeys (`34` rows = `0.025%`)
   - **Test (`150` journeys / `147,044` rows):** **`1` single journey (`ORB-0452`, `87` rows = `0.059%`)**
2. **Insufficient Diversity Across Organs, Scenarios, and Environments:**
   - **Organs:** `Critical` occurs only in `Kidney` (`12` journeys, `247` rows) and `Liver` (`4` journeys, `46` rows); **`0` `Heart` and `0` `Lungs`** journeys reach `Critical`.
   - **Scenarios:** Only `Low battery` (`9` journeys, `214` rows), `Multiple simultaneous failures` (`5` journeys, `63` rows), and `Gradual cooling degradation or ice depletion` (`2` journeys, `16` rows).
   - **Environments:** `Hot and humid` (`11` journeys, `194` rows), `Hot and dry` (`3` journeys, `77` rows), `Moderate` (`2` journeys, `22` rows), and **`0` `Cooler conditions`**.
3. **Feature / Domain Shift at the `TRI = 75.0` Boundary:**
   - `Train Critical` (`172` rows) is dominated by extreme thermal-failure journeys averaging `temp_internal_mean = 17.27°C` and `cumulative_exposure_above_4c_deg_hours = 44.22` (e.g., `ORB-0323` at `30.0°C` / `131.4` deg-h; `ORB-0195` at `25.6°C` / `78.2` deg-h; `ORB-0953` at `20.7°C` / `43.2` deg-h).
   - By contrast, the lone `Test Critical` journey (`ORB-0452`, `Kidney`, `Low battery`, `Hot and humid`) averages `temp_internal_mean = 11.49°C` and `cumulative_exposure_above_4c_deg_hours = 11.25` — **below** the `Train High` mean (`14.17` deg-h) — crossing `TRI = 75.02–77.27` due to prolonged elapsed time (`1,845–1,985` min vs `1,800` min reference, `cit_ratio = 1.103`) combined with `2.27–3.83%` battery (`system_risk = 21.8–30.0`).
   - Consequently, `ORB-0452` sits inside the `Train High` region (`9,006` rows) in feature space.
4. **Baseline Model Configuration & Unweighted Early Stopping:**
   - In the baseline pipeline, `XGBClassifier` monitored **unweighted** validation `mlogloss` (`eval_set=[(X_val, y_val)]` without `sample_weight_eval_set`), dominated `93.3%` by `Low` and ignoring the `0.025%` `Critical` slice.
   - Baseline `RandomForestClassifier` used `max_depth=18, min_samples_leaf=4` with `balanced_subsample` (a `962.73x` weight on `Critical`), yet `P(Critical)` on the `87` test rows reached only `max = 0.1239` (`mean = 0.0458`) vs `P(High) = 0.9482`, and baseline XGBoost yielded `P(Critical) max = 0.0023` (`mean = 0.0003`) vs `P(High) = 0.9996`.
   - Even in validation experiments where `tau = 0.08` threshold calibration lifted `val` Macro F1 to `0.8401` (RF), `max P(Critical)` on `ORB-0452` remained `<= 0.06` across `6x`–`15x` training-only journey oversampling, confirming that `1` test journey at the boundary cannot be separated reliably from `High` without distorting `High` precision or fabricating synthetic journeys.

### B. Why Anomaly Classification Achieves `100%` (RF) and `99.76%` (XGBoost)
1. **Exact `anomaly_label` Definition (`risk_engine.py`):**  
   `anomaly_label = 1` iff at least one of 10 current-timestep observable conditions holds:
   - `t_eff > 4.0°C` (`Temperature excursion`)
   - `t_eff < 0.0°C` (`Overcooling`)
   - `shock_peak_g >= 2.0` (`Excessive shock`)
   - `vibration_rms_g >= 0.55` (`Excessive vibration`)
   - `lid_open == 1` (`Lid opening`)
   - `battery_percentage <= 20.0` (`Low battery`)
   - `sensor_fault == 1` (`Sensor malfunction`)
   - `gps_status == "LOST"` (`GPS loss`)
   - `network_status == "OFFLINE"` (`Network loss`)
   - `stop_event == 1` (`Unexpected stop`)
2. **Direct Observable Signal Mapping (Legitimate Signals, NOT Target Leakage):**
   - Every one of those 10 triggers corresponds directly to raw ESP32-style sensor/status fields present in the `49` raw (`63` one-hot encoded) model inputs (`battery_percentage`, `temp_internal_mean`, `temperature_internal_1/2`, `vibration_rms_g`, `shock_peak_g`, `sensor_fault`, `gps_status_LOST/OK`, `network_status_OFFLINE/ONLINE`, `lid_open`, `stop_event`).
   - **Top RF Anomaly importances:** `battery_percentage` (`0.1374`), `consecutive_excursion_minutes` (`0.0901`), `temp_internal_mean` (`0.0614`), `vibration_rms_g` (`0.0574`), `sensor_fault` (`0.0572`), `gps_status_LOST` (`0.0552`), `gps_status_OK` (`0.0493`), `temperature_internal_1` (`0.0471`), `shock_peak_g` (`0.0406`).
   - **Top XGB Anomaly importances:** `consecutive_excursion_minutes` (`0.1784`), `temperature_internal_1` (`0.1246`), `vibration_rms_g` (`0.1134`), `gps_status_OK` (`0.1055`), `gps_status_LOST` (`0.0915`), `sensor_fault` (`0.0725`), `battery_percentage` (`0.0493`), `network_status_OFFLINE` (`0.0445`), `stop_event` (`0.0276`), `lid_open` (`0.0159`).
3. **Why Random Forest Achieves `100%`:**
   - The `anomaly_label` ground truth is a deterministic union of axis-aligned rectangular thresholds on observable current-minute inputs. With `662,358` training rows and `180` deep trees, Random Forest learns exact axis-aligned splits for every threshold (`battery <= 20`, `temp > 4`, `temp < 0`, `shock >= 2`, `vib >= 0.55`, plus binary/one-hot flags), reproducing the deterministic simulation rule at `100.00%` on unseen journeys.
   - This is **rule reproduction from legitimate observable sensors**, not future or target leakage. Note that for genuine *predictive* early warning (forecasting anomalies before they occur), models should target `anomaly_within_15min` rather than current-state `anomaly_label`.

---

## 2. `Critical`-Class Distribution by Journey & Split

| Split | Journey ID | Organ | Scenario | Environment | Critical Rows | TRI Range | Mean Temp (°C) | Mean Deg-Hours (>4°C) | Max CIT Ratio |
|---|---|---:|---|---|---:|---|---:|---:|---:|
| **test** | `ORB-0452` | Kidney | Low battery | Hot and humid | `87` | `75.02–77.27` | `11.49` | `11.25` | `1.103` |
| **train** | `ORB-0953` | Kidney | Low battery | Hot and dry | `45` | `75.02–76.89` | `20.70` | `43.19` | `1.061` |
| **train** | `ORB-0757` | Kidney | Multiple simultaneous failures | Hot and humid | `35` | `75.03–77.77` | `12.05` | `21.66` | `0.968` |
| **train** | `ORB-0323` | Kidney | Low battery | Hot and dry | `24` | `75.06–76.84` | `29.95` | `131.44` | `1.071` |
| **train** | `ORB-0804` | Kidney | Multiple simultaneous failures | Moderate | `13` | `75.10–76.00` | `8.47` | `7.71` | `1.292` |
| **train** | `ORB-0856` | Kidney | Gradual cooling degradation | Hot and humid | `10` | `75.01–75.90` | `17.10` | `50.56` | `1.233` |
| **train** | `ORB-0208` | Kidney | Low battery | Moderate | `9` | `75.07–76.07` | `13.84` | `23.71` | `1.054` |
| **train** | `ORB-0016` | Liver | Low battery | Hot and humid | `8` | `75.11–75.89` | `12.16` | `8.89` | `1.005` |
| **train** | `ORB-0195` | Kidney | Low battery | Hot and dry | `8` | `75.08–76.36` | `25.63` | `78.16` | `1.032` |
| **train** | `ORB-0416` | Kidney | Multiple simultaneous failures | Hot and humid | `7` | `75.03–76.09` | `10.06` | `15.14` | `1.332` |
| **train** | `ORB-0239` | Liver | Multiple simultaneous failures | Hot and humid | `6` | `75.08–75.83` | `7.88` | `2.90` | `1.392` |
| **train** | `ORB-0454` | Kidney | Gradual cooling degradation | Hot and humid | `6` | `75.12–75.60` | `10.65` | `18.00` | `1.216` |
| **train** | `ORB-0259` | Kidney | Low battery | Hot and humid | `1` | `75.03–75.03` | `8.61` | `3.41` | `0.982` |
| **val** | `ORB-0665` | Liver | Low battery | Hot and humid | `25` | `75.01–76.88` | `9.41` | `5.15` | `1.068` |
| **val** | `ORB-0690` | Liver | Low battery | Hot and humid | `7` | `75.20–75.94` | `8.97` | `2.85` | `1.012` |
| **val** | `ORB-0290` | Kidney | Multiple simultaneous failures | Hot and humid | `2` | `75.14–75.41` | `8.64` | `3.66` | `0.982` |

**Split Totals:** Train `12` journeys (`172` rows) | Val `3` journeys (`34` rows) | Test `1` journey (`87` rows).

---

## 3. Feature Leakage & Methodology Audit

- **Grouped splitting:** Verified `GroupShuffleSplit` by `transport_id` produces `700` train / `150` val / `150` test journeys with `0` overlap across all splits.
- **Preprocessor isolation:** `SimpleImputer` (median/most-frequent) and `OneHotEncoder` are fitted strictly on `X_train` only (`0` NaNs post-transform in train, val, and test).
- **Target & future leakage check:**
  - Excluded columns (`FORBIDDEN_MODEL_COLUMNS`): `transport_id`, `timestamp`, `scenario_type`, `TRI`, `preservation_risk`, `system_risk`, `risk_level`, `anomaly_label`, `anomaly_type`, `anomaly_within_15min`, `actual_duration_min`, `simulation_time_window_status`, `temperature_excursion_minutes`, `cumulative_temp_exposure_degree_hours`, `reference_time_remaining_min`.
  - Overlap with active features: **`set()` (0)**.
  - Added causal domain features (`elapsed_to_ref_ratio`, `temp_excess_above_4c`, `temp_excess_below_0c`) use strictly current-minute sensor values and fixed organ reference duration.
- **Validation/Test discipline:** `val` and `test` sets are never oversampled; `test` is never used for fitting, weighting, or hyperparameter selection.

---

## 4. Pipeline Fixes Implemented & Improvement Plan

### Genuine Fixes Applied in `train_models.py`
1. **Causal domain ratio features (`add_causal_domain_features`):** Added `elapsed_to_ref_ratio`, `temp_excess_above_4c`, and `temp_excess_below_0c` so tree splits can directly represent cold-ischemic-time ratio (`25%` of `preservation_risk`) and thermal excursion magnitude without diagonal splits.
2. **Training-only journey-preserving `Critical` oversampling (`6x`):** Replicated whole `Critical` training journeys (`12` journeys inside `train_df` only) while leaving `val` and `test` untouched (`700/150/150` split preserved).
3. **Improved model configurations:**
   - Random Forest (`risk_level`): `n_estimators=200`, `max_depth=22`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`.
   - XGBoost (`risk_level`): `n_estimators=240`, `max_depth=7`, `learning_rate=0.07`, `max_delta_step=1`, removing the unweighted `mlogloss` validation early-stopping cutoff.

### Recommended Future Improvements (for Next Dataset/Modeling Iteration)
1. **Improve `Critical` scenario diversity at dataset-generation time (future version):** Currently only `16 / 1,000` journeys cross `TRI > 75` (and `0` Heart/Lungs). Increasing the duration/severity of severe `Multiple simultaneous failures` and `Gradual cooling degradation` across all 4 organs would provide `50+` distinct `Critical` journeys and `10+` test journeys for statistically stable evaluation.
2. **Continuous TRI / Ordinal Modeling:** Predicting continuous `TRI` (as an auxiliary regression head, or ordinal binary classifiers `y >= Moderate`, `y >= High`, `y == Critical`) preserves the natural ordering `Low < Moderate < High < Critical`.
3. **Predictive Early-Warning Task:** Train models on `anomaly_within_15min` (already generated in `risk_labels.csv`) rather than current-state `anomaly_label` to evaluate true forecasting before an anomaly occurs.

---

## 5. Before-and-After Comparison (Test Set, `147,044` Rows)

| Task | Model | Before Accuracy | After Accuracy | Before Macro F1 | After Macro F1 | Before Weighted F1 | After Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `risk_level` | Random Forest | `0.9896` | **`0.9900`** | `0.6928` | **`0.6953`** | `0.9890` | **`0.9894`** |
| `risk_level` | XGBoost | `0.9923` | **`0.9953`** | `0.7118` | **`0.7202`** | `0.9921` | **`0.9951`** |
| `anomaly_label` | Random Forest | `1.0000` | **`1.0000`** | `1.0000` | **`1.0000`** | `1.0000` | **`1.0000`** |
| `anomaly_label` | XGBoost | `0.9973` | **`0.9976`** | `0.9927` | **`0.9936`** | `0.9973` | **`0.9976`** |

*Key observation:* `XGBoost` `risk_level` `Moderate` F1 improved from `0.91` to `0.95` and overall test accuracy from `99.23%` to `99.53%` (`Macro F1: 0.7118 -> 0.7202`). `Critical` recall remains `0.00` on the single test `Critical` journey (`ORB-0452`), confirming that `16` total `Critical` journeys (`1` in test) is an inherent data-scarcity boundary rather than a purely algorithmic issue.

---

## 6. Updated Test-Set Classification Reports & Confusion Matrices

### Task 1: `risk_level` — Random Forest (Test Set, `147,044` rows)
```text
              precision    recall  f1-score   support

    Critical       0.00      0.00      0.00        87
        High       0.94      0.90      0.92      1628
         Low       0.99      1.00      1.00    139651
    Moderate       0.93      0.81      0.87      5678

    accuracy                           0.99    147044
   macro avg       0.72      0.68      0.70    147044
weighted avg       0.99      0.99      0.99    147044
```
Confusion Matrix (`[Critical, High, Low, Moderate]`):
`[[0, 87, 0, 0], [0, 1459, 0, 169], [0, 0, 139498, 153], [0, 12, 1049, 4617]]`

### Task 1: `risk_level` — XGBoost (Test Set, `147,044` rows)
```text
              precision    recall  f1-score   support

    Critical       0.00      0.00      0.00        87
        High       0.93      0.93      0.93      1628
         Low       1.00      1.00      1.00    139651
    Moderate       0.93      0.97      0.95      5678

    accuracy                           1.00    147044
   macro avg       0.71      0.73      0.72    147044
weighted avg       0.99      1.00      1.00    147044
```
Confusion Matrix (`[Critical, High, Low, Moderate]`):
`[[0, 87, 0, 0], [0, 1519, 0, 109], [0, 0, 139317, 334], [0, 19, 136, 5523]]`

### Task 2: `anomaly_label` — Random Forest (Test Set, `147,044` rows)
```text
              precision    recall  f1-score   support

  Normal (0)       1.00      1.00      1.00    131848
 Anomaly (1)       1.00      1.00      1.00     15196

    accuracy                           1.00    147044
   macro avg       1.00      1.00      1.00    147044
weighted avg       1.00      1.00      1.00    147044
```
Confusion Matrix (`[Normal (0), Anomaly (1)]`):
`[[131848, 0], [0, 15196]]`

### Task 2: `anomaly_label` — XGBoost (Test Set, `147,044` rows)
```text
              precision    recall  f1-score   support

  Normal (0)       1.00      1.00      1.00    131848
 Anomaly (1)       0.98      1.00      0.99     15196

    accuracy                           1.00    147044
   macro avg       0.99      1.00      0.99    147044
weighted avg       1.00      1.00      1.00    147044
```
Confusion Matrix (`[Normal (0), Anomaly (1)]`):
`[[131530, 318], [36, 15160]]`
