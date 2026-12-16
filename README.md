# ProjectSem3 — Raspberry Pi Soil-Moisture Sensor and Humidity-Trend Prediction

Semester 3 project: a Raspberry Pi with an FC-28 soil-moisture probe and a DHT22
temperature/humidity sensor collects data from a potted plant, the log is
cleaned, and two models (direct multi-horizon linear regression and a
lightweight LSTM) predict soil moisture up to 12 hours ahead.

## Repository layout

```
ProjectSem3/
├─ data/
│  ├─ raw_readings.csv          raw log (or simulated log, same schema)
│  ├─ processed_readings.csv    de-noised series
│  ├─ normalized_readings.csv   min-max scaled series in [0, 1]
│  ├─ descriptive_stats.csv     summary statistics
│  ├─ daily_summary.csv         daily means and daily drop
│  ├─ model_comparison.csv      metrics of both models
│  ├─ metrics_regression.json   linear-regression metrics
│  ├─ metrics_lstm.json         LSTM metrics
│  └─ norm_params.json          min/max used for normalisation
├─ figures/                     all report figures (PNG, 200 dpi)
├─ models/lstm_soil.pt          trained LSTM weights
├─ src/                         Python sources
│  ├─ config.py                 shared paths and hyper-parameters
│  ├─ sensor_logger.py          live logging on the Raspberry Pi
│  ├─ simulate_data.py          synthetic five-day log (assignment fallback)
│  ├─ preprocess.py             Hampel filter, interpolation, denoising, scaling
│  ├─ analysis.py               descriptive statistics and trend figures
│  ├─ model_regression.py       direct multi-horizon linear regression
│  ├─ model_lstm.py             LSTM with 24-output trajectory head
│  ├─ compare_models.py         metrics table and error-vs-horizon figure
│  └─ evaluation.py             MAE / RMSE / R2 / MAPE helpers
├─ run_all.py                   end-to-end pipeline on a PC
└─ requirements.txt
```

## Hardware

| Component | Connection |
|---|---|
| FC-28 AO (analog) | MCP3008 CH0 (SPI0 CE0) |
| FC-28 DO (digital) | GPIO17 (optional threshold alarm) |
| FC-28 VCC / GND | 3V3 / GND |
| DHT22 DATA | GPIO4, 4.7 kΩ pull-up to 3V3 |
| MCP3008 CLK / DIN / DOUT / CS | GPIO11 / GPIO10 / GPIO9 / GPIO8 |

The Pi has no analog input, so the MCP3008 ADC is required for the FC-28 analog
channel; the digital channel alone only gives a wet/dry flag and cannot support
trend modelling.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

On the Raspberry Pi additionally install the hardware packages listed at the
bottom of `requirements.txt`.

## Run

Collect real data on the Pi (30-minute interval, five days):

```bash
python src/sensor_logger.py --interval 30 --days 5 --out data/raw_readings.csv
```

Or generate the reproducible simulated log used in the report:

```bash
python run_all.py
```

The pipeline prints every metric and writes all figures into `figures/`.

## Result summary (simulated log, 240 samples, 70/30 chronological split)

| Model | One-step MAE | One-step R² | 12 h MAE | 12 h R² |
|---|---|---|---|---|
| Linear regression (direct) | 0.042 pp | 0.999 | 0.265 pp | 0.948 |
| LSTM (16 hidden, 24 outputs) | 0.100 pp | 0.994 | 0.317 pp | 0.926 |

## Git workflow used for the project

```bash
git init
git add .
git commit -m "chore: project skeleton and data pipeline"
git branch -M main
git remote add origin https://github.com/<username>/ProjectSem3_2025.git
git push -u origin main
```

Commit after each user story is finished so that the history in Appendix A of
the report can be generated with:

```bash
git log --pretty=format:"%h|%ad|%s" --date=short
```