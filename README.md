# Campus Energy Consumption Prediction

## Project Overview

This project develops an electricity consumption forecasting, anomaly detection, and energy analysis system for the **STIEI campus in Shanghai, China**. It aims to help campus administrators understand consumption patterns, predict electricity demand, detect unusual usage, and identify opportunities to reduce energy waste.

**Important:** STIEI electricity consumption is simulated, not measured. The synthetic data is partially calibrated using real-world electricity consumption patterns from the ASHRAE Great Energy Predictor III dataset. A separate experiment evaluates forecasting models on real educational-building electricity data.

## Main Features

- Synthetic hourly electricity data for 37 campus buildings and 20 rooms in Dormitory 9 for 2026.
- Statistical calibration using real ASHRAE electricity data.
- Interactive campus map focusing on Computer Building J and Dormitory 9, including four selected rooms.
- Seasonal weekday/weekend consumption profiles and 30-day consumption history.
- Recursive 24-hour and 7-day Random Forest and LSTM forecasts.
- Model performance comparison using MAE, RMSE, MAPE, and R².
- Building-level and room-level anomaly detection and estimated additional electricity costs.
- Monthly building electricity bill projections.
- Rule-based energy insights, peak-hour identification, and load-shifting recommendations.
- Interactive question-answering assistant grounded in dashboard data.
- Historical Shanghai weather integration and a separate real-data forecasting experiment.

## ASHRAE Statistical Calibration

The script `src/calibrate_from_real_data.py` extracts electricity consumption patterns from the ASHRAE Great Energy Predictor III / Building Data Genome 2 data for 2016.

The calibration procedure selects electricity meters (meter 0), retains positive readings, and requires at least 8,000 positive hourly observations per building. Each building's consumption is normalized by its own annual mean before calculating weekday hourly profiles, weekend-to-weekday consumption ratios, and monthly multipliers. Building-level statistics are averaged with equal weighting across buildings.

| ASHRAE category | Buildings retained | Mean weekend/weekday ratio | Standard deviation across buildings |
|---|---:|---:|---:|
| Education | 431 | 0.778 | 0.167 |
| Lodging/residential | 89 | 0.972 | 0.053 |

These ratios indicate that average weekend electricity use in the selected education buildings is approximately 77.8% of weekday use, compared with 97.2% for lodging/residential buildings.

The resulting factors are saved in `data/real_calibration_factors.json` and used by the building and room simulation scripts.

### Calibrated Parameters and Assumptions

| Parameter | Basis |
|---|---|
| Teaching and dormitory hourly profiles | ASHRAE category-average weekday profiles |
| Weekend consumption ratios | ASHRAE category averages; education ratio also used for other non-dormitory categories |
| Other building categories' hourly profiles | Manually defined assumptions |
| Monthly multipliers | Calculated from ASHRAE but not applied in the current simulation |
| Seasonal variation | Assumed two-peak seasonal function with ±35% amplitude |
| Academic breaks | Assumed January, July and August reductions; multipliers of 0.30 for non-dormitory buildings and 0.40 for dormitories |
| Floor areas and base consumption | Assumed, not verified STIEI measurements |
| Random variation and anomaly scenarios | Synthetic |

The resulting dataset is **partially empirically calibrated synthetic data**, not a validated physical simulation or a substitute for campus meter readings. ASHRAE lodging/residential profiles are used as proxies for dormitory and room-level behavior.

## Electricity Data Simulation

The simulation generates hourly consumption for 2026:

| Dataset | Entities | Hourly records |
|---|---:|---:|
| `data/campus_energy_simulated.csv` | 37 buildings | 324,120 |
| `data/rooms_simulated.csv` | 20 rooms | 175,200 |

The simulation includes daily patterns, weekday/weekend differences, seasonal variation, academic breaks, random variation, and deliberately injected anomalies.

## Four-Room Monitoring — Dormitory 9

| Room | Scenario | Description |
|---|---|---|
| 9-101 | Normal | No injected anomaly |
| 9-105 | AC left on | Simulated abnormal consumption, December 27–29, 2026 |
| 9-110 | Normal | No injected anomaly |
| 9-115 | Equipment left running | Simulated overnight abnormal consumption, December 20–24, 2026 |

These are controlled test scenarios, not verified equipment faults. Users can switch between the whole dormitory and individual rooms.

## Electricity Forecasting

The system implements Random Forest and Long Short-Term Memory (LSTM) models for two horizons: 24 hours and 7 days (168 hours). The focused building and room forecasts use historical consumption, calendar information, and weather features. Recursive forecasts use earlier predictions rather than future observed electricity consumption as inputs.

The simulated forecast evaluation period begins on December 25, 2026. These are retrospective experiments on synthetic data, not live operational forecasts.

### Forecast Evaluation

- **MAE:** Mean Absolute Error (kWh).
- **RMSE:** Root Mean Squared Error (kWh).
- **MAPE:** Mean Absolute Percentage Error (%).
- **R²:** Coefficient of Determination; negative values indicate performance worse than the evaluation-set mean reference.

### Latest Focused Forecast Results

MAE in kWh on the calibrated synthetic dataset:

| Entity | RF 24h | LSTM 24h | RF 7 days | LSTM 7 days |
|---|---:|---:|---:|---:|
| Computer Building J | 5.772 | 21.680 | 6.425 | 39.038 |
| Dormitory 9 | 2.998 | 9.402 | 3.348 | 21.546 |
| Room 9-101 | 0.143 | 0.284 | 0.183 | 0.483 |
| Room 9-105 | 0.111 | 0.244 | 0.817 | 1.191 |
| Room 9-110 | 0.179 | 0.324 | 0.208 | 0.562 |
| Room 9-115 | 0.501 | 0.364 | 0.476 | 0.617 |

Random Forest achieves lower MAE for all six entities over seven days and for five of six entities over 24 hours. LSTM performs better by MAE for Room 9-115 over 24 hours. Unexpected anomaly events remain difficult to forecast. These results do not establish that Random Forest is universally superior to LSTM.

Full metrics are available in `data/unified_model_comparison.csv` and the dashboard's Model Performance tab.

## Typical Electricity Consumption Profiles

The dashboard displays typical 24-hour profiles by season and weekday/weekend for buildings and selected rooms. Academic-break periods and deliberately injected anomalies are excluded from typical-profile calculations. Profiles help identify peak periods and differences between building categories.

## Anomaly Detection and Electricity Costs

The system compares simulated observed consumption against typical consumption patterns to identify unusual usage.

### Room-Level Alerts

| Room | Detected hourly alerts | Estimated extra cost |
|---|---:|---:|
| 9-101 | 2 | ¥0.61 |
| 9-105 | 72 | ¥72.90 |
| 9-110 | 4 | ¥1.56 |
| 9-115 | 26 | ¥23.01 |

Room alerts cover the final 30 days of the simulated dataset. Rooms 9-101 and 9-110 have no injected anomalies, illustrating the possibility of false positives. Alert counts alone do not establish detection recall.

The campus-wide building experiment detected all 249 injected anomalous hours, but generated 3,673 hourly alerts overall. This illustrates the need to assess false alarms and tune detection thresholds before deployment.

### Cost Estimation

Extra consumption is estimated relative to a typical baseline using an **assumed electricity tariff of ¥0.53/kWh**. Building-level monitoring also includes monthly bill projections. These estimates are illustrative, not verified STIEI bills or tariffs.

## Energy Insights and Question-Answering Assistant

The dashboard provides a rule-based energy insights module that identifies typical peak hours, highlights peak periods visually, suggests load shifting, summarizes anomalies, and displays estimated additional costs.

The **Ask a question** tab lets users ask about the selected building or room, including:

- Why is this flagged?
- What's the forecast for tomorrow?
- What is the peak usage time?
- How much did anomalies cost?
- Which model is more accurate?
- Any energy-saving suggestions?

The assistant matches supported question types using programmed keyword rules and retrieves answers from the generated dashboard data. It does not use a generative language model or require an external AI API. Its question coverage is limited, and forecast answers refer to the stored simulation period rather than the current date.

## Weather Data Integration

Historical hourly Shanghai weather data from Open-Meteo provides air temperature and relative humidity features for the focused forecasts. Weather from **December 25–31, 2025** is aligned with the simulated forecast period of **December 25–31, 2026** as a proxy.

This is not a validated operational weather forecast for December 2026, nor does it mean the entire annual synthetic electricity dataset was generated from measured weather.

## Real-Data Experiment — ASHRAE

A separate experiment evaluates forecasting models on real electricity data from 30 educational buildings in 2016, using a chronological training period (January–October) and test period (November–December).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 28.865 | 45.184 | 0.980 |
| Hourly-profile baseline | 19.910 | 33.564 | 0.989 |
| Last-week baseline | 13.089 | 27.414 | 0.993 |
| Random Forest (time features) | 16.047 | 28.712 | 0.992 |
| Random Forest + lags | 10.129 | 20.690 | 0.996 |
| Gradient Boosting + lags | 9.949 | 20.441 | 0.996 |
| LSTM | 7.252 | 15.954 | 0.997 |

LSTM achieves the lowest MAE in this real-data experiment. The lag-based ASHRAE evaluation uses observed historical consumption during the test period (one-step-ahead evaluation), so its results are not directly comparable with recursive multi-day STIEI forecasts. The experiment evaluates forecasting on real buildings but does not validate predictions for STIEI itself.

The large original ASHRAE dataset files are not included in this repository.

## Interactive Dashboard

The dashboard provides seven views for each selected entity: 24h profile, 30-day history, 24h forecast, 7-day forecast, Insights, Model performance, and Ask a question. Forecast charts display simulated actual consumption, model predictions, and a temperature overlay where available.

## Project Structure

```text
campus-energy-project/
├── dashboard/
│   ├── index.html
│   ├── script.js
│   ├── style.css
│   ├── campus_map.jpg
│   └── data.json
├── src/
│   ├── calibrate_from_real_data.py
│   ├── simulate_data.py
│   ├── simulate_rooms.py
│   ├── evaluate_models.py
│   ├── forecast_short_term.py
│   ├── forecast_buildings_j9.py
│   ├── forecast_rooms.py
│   ├── anomaly_detection.py
│   ├── detect_room_anomalies.py
│   ├── generate_insights.py
│   ├── fetch_real_weather.py
│   ├── generate_weather.py
│   ├── weather_source.py
│   ├── typical_profiles.py
│   ├── build_dashboard_data.py
│   ├── build_comparison_table.py
│   ├── build_map2_data.py
│   └── ashrae_experiment.py
├── data/
├── notebooks/
└── README.md
```

## Technologies

- Python: Pandas, NumPy, scikit-learn, TensorFlow/Keras, Matplotlib.
- Frontend: HTML, CSS, JavaScript, SVG.
- Weather: Open-Meteo historical weather API.
- Version control: Git and GitHub.

## Run the Dashboard

The repository includes generated dashboard data, so model retraining is not required to view the existing results.

From the project root, run:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/dashboard/ in a browser. Stop the server with Ctrl+C.

## Regenerate the Results

Use a Python virtual environment with the project dependencies installed. The original ASHRAE files are required to rerun calibration or the real-data experiment. The committed calibration JSON can be reused without downloading the raw dataset. The focused forecast scripts also require their weather inputs.

From the project root, run the following in order (rerun calibration separately if the original dataset is available):

```bash
python3 src/simulate_data.py
python3 src/simulate_rooms.py
python3 src/evaluate_models.py
python3 src/forecast_short_term.py
python3 src/forecast_buildings_j9.py
python3 src/forecast_rooms.py
python3 src/typical_profiles.py
python3 src/anomaly_detection.py
python3 src/detect_room_anomalies.py
python3 src/generate_insights.py
python3 src/build_comparison_table.py
python3 src/build_map2_data.py
```

The comparison builder also uses the existing ASHRAE experiment results. To regenerate those, run `python3 src/ashrae_experiment.py` with the original dataset available before building the comparison table. To regenerate calibration factors, run `python3 src/calibrate_from_real_data.py` before the simulation scripts.

The focused dashboard builder (`src/build_map2_data.py`) generates `data/map2_data.json` and automatically updates `dashboard/data.json` when the dashboard directory exists. No manual copy is required.

The general-campus builder (`src/build_dashboard_data.py`) is retained for the earlier 37-building dashboard format. It is not required for the current focused dashboard and should not be run as part of this pipeline, because it can overwrite `dashboard/data.json` with an incompatible structure. If that happens, rerun `python3 src/build_map2_data.py` to restore the focused dashboard data.

## Data Sources

- STIEI electricity: partially empirically calibrated synthetic building and room data.
- ASHRAE Great Energy Predictor III: real-world electricity measurements and building metadata, used for statistical calibration and a separate forecasting experiment. https://www.kaggle.com/competitions/ashrae-energy-prediction/data
- Shanghai weather: historical Open-Meteo data. https://open-meteo.com/

## Research Limitations

- No verified STIEI electricity meter data, floor areas, or tariffs are used.
- ASHRAE category-average patterns may not represent the specific campus or individual dormitory rooms.
- Seasonal and academic-break effects remain assumptions.
- Historical weather is a proxy for the simulated forecast period.
- Anomaly scenarios are injected, and the controlled baseline construction uses knowledge of those scenarios; operational detection requires further validation.
- Forecast accuracy depends on the dataset, horizon, model configuration, and evaluation protocol.
- The rule-based assistant supports limited question types and cannot independently diagnose equipment faults.

## Project Purpose

This project demonstrates how empirical statistical calibration, machine learning, anomaly detection, energy analysis, and an interactive dashboard can support campus electricity management. The synthetic campus demonstration and separate real-data experiment provide complementary evidence of the system's capabilities and limitations. Deployment would require verified campus measurements and further validation.
