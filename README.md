# ProjectSem3 — Raspberry Pi Soil-Moisture Sensor and Humidity-Trend Prediction

Semester 3 project: a Raspberry Pi with an FC-28 soil-moisture probe (through an
MCP3008 ADC) and a DHT22 temperature/humidity sensor monitors a potted plant for
five days, the log is cleaned, and two models (direct multi-horizon linear
regression and a lightweight LSTM) predict soil moisture up to 12 hours ahead.

## Data provenance

The log committed here is the reproducible **synthetic** log written by
`src/simulate_data.py`. It uses exactly the schema of the live logger
(`src/sensor_logger.py`: timestamp, `adc_raw`, `soil_moisture_pct`,
`temperature_c`, `air_humidity_pct`), so the pipeline does not care which of the
two produced `data/raw_readings.csv`; it was used because the rig could not be
left running unattended for five days inside the sprint window.

* Acquisition window: 2026-12-09 08:00 – 2026-12-14 07:30, 240 samples at 30 min.
* Site climate: the air channels are mapped onto December conditions for Pukou,
  Nanjing (daily mean about 6 °C, night minima near freezing, afternoon maxima
  around 10 °C; relative humidity 55.6–94.7 % peaking before dawn). The mapping is
  affine and leaves the soil channel and the ADC counts untouched, so the drying
  curve is the same series the model would see from the real probe.
* Injected hardware faults: five probe spikes, one isolated temperature glitch
  and a three-sample dropout. The Hampel filter in `src/preprocess.py` flags
  exactly those (5 soil, 1 temperature, 0 humidity) because its threshold floor
  is scaled per channel to four times that channel's own 30-minute step noise;
  the three gaps plus the five spikes are the 8 repaired samples (3.3 %).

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
│  ├─ metrics_regression.json   linear-regression metrics, per-horizon MAE
│  ├─ metrics_lstm.json         LSTM metrics, per-horizon MAE
│  ├─ metrics_recursive.json    recursive one-step baseline (12 h roll-out)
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

Or regenerate the reproducible log and every table and figure used in the report:

```bash
python run_all.py
```

The pipeline prints every metric and writes all figures into `figures/`.

## Result summary (240 samples, 70/30 chronological split)

| Model | One-step MAE | One-step R² | 12 h MAE | 12 h R² |
|---|---|---|---|---|
| Linear regression (direct, one fit per horizon) | 0.042 pp | 0.9988 | 0.263 pp | 0.9487 |
| LSTM (24 hidden units, 1,752 parameters, delta target) | 0.099 pp | 0.9938 | 0.314 pp | 0.9288 |

A recursive baseline (the one-step model rolled out 24 times) reached 0.25 pp
over 12 h, i.e. level with the direct model. The direct formulation is used
because its error is bounded at every horizon and each horizon can be validated
on its own, not because recursion failed numerically.

## Git workflow used for the project

```bash
git init
git add .
git commit -m "chore: project skeleton and data pipeline"
git branch -M main
git remote add origin https://github.com/Lijinbai123/ProjectSem3_2025.git
git push -u origin main
```

Commit after each user story is finished so that the history in Appendix A of
the report can be generated with:

```bash
git log --pretty=format:"%h|%ad|%s" --date=short
```
