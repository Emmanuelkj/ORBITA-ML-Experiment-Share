# ORBITA Full-Dataset Quality Audit Report

**Target dataset:** `data/generated/` (`1,000` synthetic journeys, `942,875` minute-level rows)  
**Audit script:** `audit.py` (executed vectorized against full CSVs in `18.96s`)  
**Engineering Disclaimer:** All values, scenarios, TRI scores, and anomaly labels are synthetic engineering simulations and are **not** clinically validated.

---

## Executive Summary

| Audit Section | Status | Key Finding |
|---|---|---|
| 1. Dataset Integrity | **PASS** | Exact `1,000` journeys, `942,875` rows, exact organ counts, all 12 scenarios, `0` duplicates, `0` timestamp gaps, matching IDs across all 4 CSVs |
| 2. Temperature & Cooling | **PASS** | Strong thermal inertia (`lag-1 r = 0.998747`), smooth physics (`max |ΔT| = 1.388°C` without sensor faults), verified manual non-thermostat cooling and higher battery drain when cooling is `ON` |
| 3. Risk Engine | **PASS** | `TRI` bounded `[0.54, 77.77]`, `0` rounded `TRI -> risk_level` mismatches, preserved separation between `preservation_risk` and `system_risk` |
| 4. Anomalies | **PASS** | Event-windowed anomalies (`11.34%` overall), `0.35%` mild thermal drifts in hot `Normal transport` (`median = 0.00%`), `0` `anomaly_within_15min` boundary errors |
| 5. ML Readiness | **WARNING** | Zero journey-level split leakage, zero forbidden/future-derived inputs, and `0` NaNs after preprocessing; **warning:** `Critical` class appears in only `16` distinct journeys (`12` train / `3` val / `1` test journey), making test-set `Critical` metrics statistically fragile |
| 6. Performance | **PASS** | Total CSV footprint `~575.4 MB`, loads `combined_dataset.csv` in `4.22s` using `599.87 MB` RAM |

**Model-Training Readiness Verdict:** **READY WITH DOCUMENTED CAVEAT.** The dataset has zero schema, leakage, continuity, or preprocessing defects and is ready for model training (`python train_models.py`), provided evaluation reports explicitly note the extreme rarity of the `Critical` class (`1` test journey / `87` rows) rather than artificially altering labels.

---

## 1. Dataset Integrity — **PASS**

- **Journeys:** `1,000` total, `1,000` unique `transport_id`s (`ORB-0001` through `ORB-1000`).
- **Combined rows:** `942,875` rows × `64` columns in `combined_dataset.csv`.
- **Organ distribution:** `Kidney`: `350`, `Liver`: `300`, `Heart`: `200`, `Lungs`: `150` (cornea excluded).
- **Scenario representation:** All `12` scenarios represented (`Normal transport`: `306`, `Lid opening`: `83`, `Traffic delay`: `81`, `Gradual cooling degradation or ice depletion`: `75`, `Low battery`: `63`, `Rough road`: `63`, `GPS or network loss`: `62`, `Poor initial cooling`: `61`, `Overcooling`: `59`, `Multiple simultaneous failures`: `55`, `Unexpected transport stop`: `51`, `Sensor malfunction`: `41`).
- **Environmental profile distribution:** `Hot and humid`: `361`, `Moderate`: `255`, `Hot and dry`: `244`, `Cooler conditions`: `140`.
- **Duplicates & timestamp continuity:**
  - Duplicate `(transport_id, elapsed_minutes)`: `0` in `sensor_readings.csv`, `0` in `risk_labels.csv`, `0` in `combined_dataset.csv`.
  - Timestamp continuity: `bad_start = 0`, `bad_elapsed_step = 0`, `bad_60s_step = 0`.
- **Cross-file ID consistency:** All 4 CSVs (`journeys.csv`, `sensor_readings.csv`, `risk_labels.csv`, `combined_dataset.csv`) share the exact same `1,000` `transport_id`s.

---

## 2. Temperature & Cooling — **PASS**

- **Internal temperature summary (`942,875` rows):**
  - `temperature_internal_1` (`940,759` non-null): `mean = 1.9692°C`, `std = 1.5252°C`, `min = -2.279°C`, `max = 30.923°C`
  - `temperature_internal_2` (`940,347` non-null): `mean = 1.9467°C`, `std = 1.4524°C`, `min = -2.310°C`, `max = 30.991°C`
  - `temp_internal_mean` (`942,875` non-null): `mean = 1.9575°C`, `std = 1.4635°C`, `min = -2.276°C`, `max = 30.957°C`
- **By organ (`temp_internal_mean`):**
  - `Heart` (`62,679`): `min = -2.019°C`, `mean = 1.999°C`, `std = 0.969°C`, `max = 9.049°C`
  - `Kidney` (`647,820`): `min = -2.276°C`, `mean = 1.968°C`, `std = 1.625°C`, `max = 30.957°C`
  - `Liver` (`185,372`): `min = -2.145°C`, `mean = 1.913°C`, `std = 1.046°C`, `max = 12.670°C`
  - `Lungs` (`47,004`): `min = -2.078°C`, `mean = 1.933°C`, `std = 0.998°C`, `max = 8.860°C`
- **Temperature bands (`temp_internal_mean`):** `< 0°C`: `16,032`, `0–4°C`: `900,780`, `> 4°C`: `26,063`, `> 8°C`: `7,805`.
- **Thermal inertia & dynamics:**
  - Lag-1 within-journey autocorrelation: `0.998747`.
  - Minute-to-minute `|ΔT|`: `mean = 0.0537°C`, `p95 = 0.1330°C`, `p99 = 0.1780°C`; max excluding sensor-fault boundaries is `1.388°C` (overall max `6.129°C` occurs exclusively when a `+12°C` drifted sensor recovers at a `sensor_fault` boundary).
- **Manual cooling & non-thermostat verification:**
  - Commands issued: `5,970` `COOLING_ON` (`5,927` -> `ON`, `43` -> `DEGRADED`), `5,244` `COOLING_OFF` (`5,244` -> `OFF`).
  - Wide trigger temperature dispersion confirms manual human checks rather than an automatic thermostat: `COOLING_ON` at `-1.76°C` to `9.86°C` (`std = 0.710°C`); `COOLING_OFF` at `-2.05°C` to `7.53°C` (`std = 0.476°C`); `Normal transport` cycle duration `12.0–1,722.0` min (`std = 99.24` min).
- **Battery consumption:**
  - `ON`: `0.03699 %/min` (`2.220 %/hr`) across `631,647` steps
  - `DEGRADED`: `0.04072 %/min` (`2.443 %/hr`) across `48,488` steps
  - `OFF`: `0.01475 %/min` (`0.885 %/hr`) across `253,660` steps
  - `UNAVAILABLE`: `0.02114 %/min` (`1.268 %/hr`) across `8,080` steps
- **Overcooling & cooling degradation:**
  - `Overcooling` scenario: `12,919 / 55,273` rows `< 0°C` (`min = -2.276°C`).
  - `Gradual cooling degradation or ice depletion`: `28,804 / 63,250` rows `DEGRADED`, `7,849` rows `> 4°C` (`max = 17.958°C`).

---

### 3. Risk Engine — **PASS**

- **Score ranges:** `TRI` `[0.54, 77.77]`, `preservation_risk` `[0.00, 93.33]`, `system_risk` `[1.01, 62.06]`.
- **Rounded `TRI` vs `risk_level` mismatches:** `0` across all `942,875` rows.
- **Risk category distribution (rows and distinct journeys):**
  - `Low`: `878,702` rows (`93.194%`) across `1,000` distinct journeys
  - `Moderate`: `52,001` rows (`5.515%`) across `338` distinct journeys
  - `High`: `11,879` rows (`1.260%`) across `88` distinct journeys
  - `Critical`: `293` rows (`0.031%`) across `16` distinct journeys
- **Separation of Preservation vs System Risk (`GPS or network loss`):**
  - `GPS=OK, NET=ONLINE`: `preservation_risk = 7.166`, `system_risk = 5.867`
  - `GPS=LOST, NET=ONLINE`: `preservation_risk = 7.929`, `system_risk = 8.585`
  - `GPS=LOST, NET=OFFLINE`: `preservation_risk = 7.177`, `system_risk = 10.592`
  - `GPS/network` outages raise `system_risk` without inflating `preservation_risk`.

---

### 4. Anomalies — **PASS**

- **Counts by `anomaly_type` (`103,614` anomaly rows = `10.989%` of `942,875`):**
  - `None`: `839,261` (`89.011%`)
  - `Multiple anomalies`: `26,758` (`2.838%`)
  - `Low battery`: `19,713` (`2.091%`)
  - `Temperature excursion`: `16,333` (`1.732%`)
  - `Overcooling`: `15,305` (`1.623%`)
  - `GPS loss`: `6,836` (`0.725%`)
  - `Sensor malfunction`: `6,136` (`0.651%`)
  - `Excessive vibration`: `5,298` (`0.562%`)
  - `Unexpected stop`: `3,447` (`0.366%`)
  - `Network loss`: `3,220` (`0.342%`)
  - `Lid opening`: `568` (`0.060%`)
- **Scenario & journey anomaly rates:**
  - `Normal transport`: `1,010 / 290,004` rows (`0.35%`; per-journey `median = 0.0000`, `max = 0.0471`). All `1,010` rows are mild `Temperature excursion` drifts (`<= 4.884°C`) in `Hot and humid` (`552`), `Hot and dry` (`333`), and `Moderate` (`125`) environments due to imperfect manual check intervals (`0` in `Cooler conditions`).
  - `Low battery` (`39.72%`), `Multiple simultaneous failures` (`27.75%`), `GPS or network loss` (`24.90%`), `Overcooling` (`23.79%`), `Rough road` (`22.44%`), `Sensor malfunction` (`21.97%`), `Gradual cooling degradation` (`12.41%`), `Unexpected stop` (`6.45%`), `Poor initial cooling` (`3.66%`), `Lid opening` (`2.68%`), `Traffic delay` (`1.21%`).
- **`anomaly_within_15min` boundary check:** `0` verification errors across all `942,875` rows and `0` non-zero final-row bleed-overs across journey boundaries.

---

### 5. Machine-Learning Readiness — **WARNING**

- **Journey-level label coverage:**
  - `risk_level`: `Low` (`1,000` journeys), `Moderate` (`338`), `High` (`88`), `Critical` (`16`).
  - `anomaly_label`: `736` journeys contain `>= 1` anomaly row; `264` journeys have `0` anomaly rows; all `1,000` journeys contain normal rows (`0`).
- **Simulated `GroupShuffleSplit` (`seed=42`):**
  - `train`: `700` journeys (`662,358` rows) — `Low`: `700` (`614,573`), `Moderate`: `244` (`38,607`), `High`: `58` (`9,006`), `Critical`: `12` (`172`); `anomaly=1`: `514` journeys (`69,820` rows).
  - `val`: `150` journeys (`133,473` rows) — `Low`: `150` (`124,478`), `Moderate`: `51` (`7,716`), `High`: `17` (`1,245`), `Critical`: `3` (`34`); `anomaly=1`: `114` journeys (`18,598` rows).
  - `test`: `150` journeys (`147,044` rows) — `Low`: `150` (`139,651`), `Moderate`: `43` (`5,678`), `High`: `13` (`1,628`), `Critical`: `1` (`87`); `anomaly=1`: `108` journeys (`15,196` rows).
  - Zero `transport_id` overlap across splits.
- **WARNING on `Critical` class evaluation:** Although all 4 risk classes appear in train, val, and test, only **1 distinct journey** (`87` rows) in the test split reaches `Critical`. Macro-averaged `risk_level` F1 on the test split will therefore be sensitive to that single journey's `TRI > 75` boundary behavior.
- **Leakage & preprocessing verification:**
  - `49` candidate inputs (`39` numeric, `10` categorical) -> `63` transformed features.
  - Forbidden column overlap: `set()` (`0` forbidden, target-derived, or future-derived fields present).
  - Missing sensor & GPS `NaN`s cleanly handled by `SimpleImputer`: `0` `NaN`s in preprocessed `train`, `val`, and `test` matrices.

---

### 6. Performance — **PASS**

- **Disk footprint (`data/generated/`):**
  - `combined_dataset.csv`: `394,825,002` bytes (`376.53 MB`)
  - `sensor_readings.csv`: `134,846,838` bytes (`128.60 MB`)
  - `risk_labels.csv`: `73,520,915` bytes (`70.12 MB`)
  - `journeys.csv`: `157,463` bytes (`0.15 MB`)
  - `generation_summary.json` (`2,061` B), `scenario_summary.csv` (`1,072` B), `organ_summary.csv` (`286` B)
- **Load time & memory footprint:**
  - `journeys.csv` + `sensor_readings.csv` + `risk_labels.csv`: loaded in `2.50s` (`0.22 MB` + `217.44 MB` + `122.36 MB` = `340.02 MB` RAM).
  - `combined_dataset.csv`: loaded in `4.22s` (`599.87 MB` RAM).
  - Full vectorized audit completed in `18.96s` with modest RAM usage suitable for standard laptops.
