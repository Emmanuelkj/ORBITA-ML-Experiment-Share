# ORBITA Shared Dataset Directory

## Contents

### 1. `data/generated/` (Full 1,000-Journey Experiment Dataset, `seed=42`)
To stay below GitHub's **100 MB individual file-size limit** while preserving 100% of the exact original rows, columns, and labels:

| File | Original Size | Shared File | Shared Size |
|---|---:|---|---:|
| `journeys.csv` | 157,463 B (`0.15 MB`) | `journeys.csv` | `0.15 MB` |
| `scenario_summary.csv` | 1,072 B | `scenario_summary.csv` | `1,072 B` |
| `organ_summary.csv` | 286 B | `organ_summary.csv` | `286 B` |
| `generation_summary.json` | 2,061 B | `generation_summary.json` | `2,061 B` |
| `sensor_readings.csv` | 134,846,838 B (`128.60 MB`) | `sensor_readings.csv.gz` | `32.82 MB` |
| `risk_labels.csv` | 73,520,915 B (`70.12 MB`) | `risk_labels.csv.gz` | `13.86 MB` |
| `combined_dataset.csv` | 394,825,002 B (`376.53 MB`) | `combined_dataset.csv.gz` | `70.79 MB` |

> **GitHub Note:** `combined_dataset.csv.gz` (`70.79 MB`) and `models/risk_classifier/rf_risk_level.joblib` (`62.24 MB`) are under GitHub's hard `100 MB` limit, though GitHub displays a soft warning for files above `50 MB`. If preferred, track `*.gz` and `*.joblib` with Git LFS (`git lfs track "*.gz" "*.joblib"`).

All Python scripts in `src/` (`train_models.py`, `evaluate_models.py`, `visualize_dataset.py`, `audit.py`) read `.csv.gz` files transparently via `config.resolve_dataset_path()`.

To decompress `.csv.gz` files into raw `.csv` manually in Python/PowerShell:

```powershell
python -c "import gzip, shutil, pathlib; [shutil.copyfileobj(gzip.open(p,'rb'), open(str(p)[:-3],'wb')) for p in pathlib.Path('data/generated').glob('*.csv.gz')]"
```

### 2. `data/sample/` (Quick 10-Journey Smoke Sample, `seed=42`)
Uncompressed 10-journey dataset (`10,686` rows) for rapid loading, unit tests, and inference sanity checks.

### 3. Integrity Verification
Checksums for every dataset file and model artifact are stored in `SHA256SUMS.txt` at the repository root. Verify in PowerShell:

```powershell
python -c "import hashlib, pathlib; bad=[l for l in pathlib.Path('SHA256SUMS.txt').read_text().splitlines() if l and hashlib.sha256(open(l.split()[1],'rb').read()).hexdigest()!=l.split()[0]]; print('ALL OK' if not bad else bad)"
```
