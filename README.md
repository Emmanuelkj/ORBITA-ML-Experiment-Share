# ORBITA — ML Experiment Share Repository

> **Engineering & Scientific Disclaimer:**  
> **ORBITA** is an AI-enabled organ transportation monitoring engineering prototype evaluated on **synthetic sensor readings**. All Transport Risk Index (TRI) scores, risk levels, anomaly labels, and trained models are **synthetic engineering targets** and are **NOT clinically validated**. They must not be used to assess clinical organ viability or transplant suitability.

---

## 1. Project Overview

ORBITA models a low-cost ESP32 retrofit monitoring system for conventional **Static Cold Storage (SCS)** organ transport boxes with active cooling under **manual operator control**.

This self-contained repository packages:
1. The **full 1,000-journey synthetic dataset** (`data/generated/`, compressed `.csv.gz` for GitHub compatibility) plus a **10-journey sample** (`data/sample/`).
2. All **trained Random Forest and XGBoost models**, standalone **preprocessors/encoders**, **feature metadata**, **hyperparameters**, and exact **train/val/test journey IDs** (`models/`).
3. Complete **simulation, TRI risk-engine, feature-engineering, training, evaluation, visualization, and audit scripts** (`src/`).
4. **Evaluation reports, confusion matrices, quality audits, ML failure diagnosis, and benchmark comparison guide** (`reports/`).
5. Automated **pytest** verification suite (`tests/`) and Windows batch helpers (`scripts/`).

---

## 2. Dataset Details (`seed = 42`)

- **Total journeys:** `1,000`
- **Total sensor-reading rows:** `942,875` (`1-minute` interval)
- **Organ distribution:**
  - `Kidney`: `350` journeys (`30h` reference, `24–36h` planning range)
  - `Liver`: `300` journeys (`10h` reference, `8–12h` planning range)
  - `Heart`: `200` journeys (`5h` reference, `4–6h` planning range)
  - `Lungs`: `150` journeys (`5h` reference, `4–6h` planning range)
- **Transport scenarios (`12` total, all represented):** `Normal transport`, `Gradual cooling degradation or ice depletion`, `Lid opening`, `Traffic delay`, `Rough road`, `Low battery`, `Sensor malfunction`, `GPS or network loss`, `Poor initial cooling`, `Overcooling`, `Unexpected transport stop`, `Multiple simultaneous failures`.
- **Environmental profiles (`4` synthetic Indian profiles):** `Hot and humid`, `Hot and dry`, `Moderate`, `Cooler conditions`.

See [`data/README.md`](data/README.md) for file sizes, decompression commands, and `SHA256SUMS.txt` verification.

---

## 3. Rule-Based Transport Risk Index (TRI)

TRI separates thermal preservation exposure from hardware/system reliability (`0–100` scale):

- **Preservation Risk (`80%` of TRI):**
  - Temperature exposure (cumulative degree-hours outside `0–4°C` + instantaneous deviation): `40%`
  - Cold ischemic time (elapsed vs organ reference duration): `25%`
  - Temperature trend/history (rolling slope & recent excursion ratio): `15%`
  - Cooling performance (`DEGRADED`/`UNAVAILABLE`/`OFF` under thermal demand): `20%`
- **System Risk (`20%` of TRI):**
  - Shock (`shock_peak_g`): `30%`
  - Vibration (`vibration_rms_g`): `20%`
  - Lid opening: `20%`
  - Battery depletion: `20%`
  - Sensor/connectivity reliability (`sensor_fault`, GPS loss, network loss): `10%`

$$\text{TRI} = 0.80 \times \text{Preservation Risk} + 0.20 \times \text{System Risk}$$

| TRI Range | Risk Category |
|---|---|
| `0–25` | `Low` |
| `26–50` | `Moderate` |
| `51–75` | `High` |
| `76–100` | `Critical` |

---

## 4. Training Methodology & Model Configuration

- **Grouped Splitting:** `GroupShuffleSplit` by `transport_id` (`seed=42`) producing **`700` training journeys** (`662,358` rows), **`150` validation journeys** (`133,473` rows), and **`150` test journeys** (`147,044` rows) with **zero journey overlap** (`models/split_info.json`).
- **Leakage Prevention:**
  - `SimpleImputer` (median for numerics, most-frequent for categoricals) and `OneHotEncoder(handle_unknown="ignore")` are fitted **strictly on training data only**.
  - Excluded columns (`FORBIDDEN_MODEL_COLUMNS` in `src/config.py`): `transport_id`, `timestamp`, `scenario_type`, `TRI`, `preservation_risk`, `system_risk`, `risk_level`, `anomaly_label`, `anomaly_type`, `anomaly_within_15min`, `actual_duration_min`, `simulation_time_window_status`, `temperature_excursion_minutes`, `cumulative_temp_exposure_degree_hours`, `reference_time_remaining_min`.
  - All engineered features use strictly past and current (`<= t`) observations.
- **Training-Only Imbalance Handling (`risk_level`):** `6x` whole-journey oversampling of `Critical` training journeys applied **only inside the training split** (`val` and `test` remain untouched).
- **Model Hyperparameters (`models/model_config.json`):**
  - **Random Forest (`risk_level`):** `n_estimators=200`, `max_depth=22`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`, `random_state=42`.
  - **XGBoost (`risk_level`):** `n_estimators=240`, `max_depth=7`, `learning_rate=0.07`, `subsample=0.85`, `colsample_bytree=0.85`, `max_delta_step=1`, `sample_weight="balanced"`, `tree_method="hist"`, `random_state=42`.
  - **Random Forest (`anomaly_label`):** `n_estimators=180`, `max_depth=18`, `min_samples_leaf=4`, `class_weight="balanced_subsample"`, `random_state=42`.
  - **XGBoost (`anomaly_label`):** `n_estimators=220`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `scale_pos_weight=8.4867`, `early_stopping_rounds=20`, `tree_method="hist"`, `random_state=42`.

---

## 5. Current Test-Set Model Results & Known Limitations

### Risk Classification (`risk_level`, `147,044` test rows)

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Random Forest | `99.00%` | `0.6953` |
| XGBoost | `99.53%` | `0.7202` |

### Anomaly Classification (`anomaly_label`, `147,044` test rows)

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Random Forest | `100.00%` | `1.0000` |
| XGBoost | `99.76%` | `0.9936` |

### Critical Limitations (Read Before Benchmarking)
1. **`0%` `Critical` Recall on Test Set:** Across all `1,000` journeys, only **`293` rows across `16` journeys** reach `Critical` (`TRI > 75`). The held-out test set contains **`87` `Critical` rows, all originating from a single journey (`ORB-0452`)**. Unlike the `12` `Critical` training journeys (which average `17.27°C` and `44.22` degree-hours above `4°C`), `ORB-0452` reaches `TRI > 75` via prolonged duration (`1,845–1,985` min) and depleted battery (`2.27–3.83%`) at moderate overheating (`11.49°C` / `11.25` degree-hours), placing it inside the `Train High` feature cluster. Consequently, current models cannot reliably detect `Critical` cases. See [`reports/ml_diagnosis.md`](reports/ml_diagnosis.md).
2. **Rule-Reproducing Anomaly Labels:** `anomaly_label` is generated from predefined deterministic rules on observable current-minute sensor/status fields (`temp > 4°C`, `temp < 0°C`, `shock >= 2.0g`, `vib >= 0.55g`, `battery <= 20%`, `lid_open`, `sensor_fault`, `gps_status`, `network_status`, `stop_event`). The models learn to reproduce these observable rules rather than discovering unknown anomalies.
3. **Not Clinically Validated:** All labels and metrics represent synthetic engineering simulations only.

---

## 6. Environment & Dependencies

Recorded training/verification environment (`environment_info.txt`):
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.13.7`
- **Packages (`requirements.txt`):** `numpy==2.4.6`, `pandas==3.0.3`, `scikit-learn==1.8.0`, `xgboost==3.4.1`, `matplotlib==3.11.2`, `joblib==1.5.3`, `pytest==9.1.1`.

---

## 7. Teammate Quickstart (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the directory
git clone <YOUR_GITHUB_REPO_URL>
cd ORBITA-ML-Experiment-Share

# 2. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install exact pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify dataset & model checksums (optional, recommended)
python -c "import hashlib, pathlib; bad=[l for l in pathlib.Path('SHA256SUMS.txt').read_text().splitlines() if l and hashlib.sha256(open(l.split()[1],'rb').read()).hexdigest()!=l.split()[0]]; print('ALL OK' if not bad else bad)"

# 5. (Optional) Extract .csv.gz files to raw .csv (scripts also read .csv.gz directly)
python -c "import gzip, shutil, pathlib; [shutil.copyfileobj(gzip.open(p,'rb'), open(str(p)[:-3],'wb')) for p in pathlib.Path('data/generated').glob('*.csv.gz')]"

# 6. Run the dataset & ML-readiness audit
python src\audit.py

# 7. Run automated pytest suite
pytest -q

# 8. Load saved models and verify live inference on the held-out test split
python src\evaluate_models.py --verify-live

# 9. View saved evaluation report summary
python src\evaluate_models.py
```

### Loading Saved Models in Python
```python
import json, joblib, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "src")
from train_models import add_causal_domain_features

sample = pd.read_csv("data/sample/combined_dataset.csv").head(5)
for c in sample.columns:
    if pd.api.types.is_bool_dtype(sample[c]):
        sample[c] = sample[c].astype(int)
sample = add_causal_domain_features(sample)

feat_meta = json.loads(Path("models/feature_names.json").read_text())
cols = feat_meta["raw_numeric_features"] + feat_meta["raw_categorical_features"]

rf_risk = joblib.load("models/risk_classifier/rf_risk_level.joblib")
X = rf_risk["preprocessor"].transform(sample[cols])
preds = rf_risk["label_encoder"].inverse_transform(rf_risk["model"].predict(X))
print(preds)
```

### Comparing Against Another Implementation
Follow [`reports/COMPARISON_GUIDE.md`](reports/COMPARISON_GUIDE.md) to ensure identical `models/split_info.json` test journeys, leakage exclusions, and fair metric comparisons.
