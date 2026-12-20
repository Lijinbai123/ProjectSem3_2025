"""Generate a reproducible five-day sensor log.

The assignment allows simulated data when continuous access to the hardware is
impractical ("If data collection is challenging, use public datasets or
simulate sensor data").  This script produces a log with exactly the same
schema as ``sensor_logger.py`` so that every downstream stage can be executed
on a normal PC and then re-run unchanged against real hardware.

Physical model behind the synthetic signal
------------------------------------------
* soil moisture decays roughly exponentially while the plant is not watered,
* soil moisture shows a shallow diurnal ripple driven by evaporation,
* air temperature follows a diurnal cycle with a warmer fourth day,
* relative air humidity moves inversely to temperature,
* the FC-28 analog channel is mapped to a 10-bit ADC value (dry -> high),
* a handful of outliers and three dropped samples mimic real logger faults.
"""

import numpy as np
import pandas as pd

from config import RAW_CSV, SAMPLE_MINUTES, SEED

DAYS = 5
START = "2026-12-09 08:00:00"
STEPS_PER_DAY = 24 * 60 // SAMPLE_MINUTES


def build_frame(rng: np.random.Generator, n: int) -> pd.DataFrame:
    t_days = np.arange(n) / STEPS_PER_DAY
    hour = (8 + t_days * 24) % 24

    moisture = 30.0 + 38.0 * np.exp(-0.22 * t_days)
    moisture += 0.55 * np.sin(2 * np.pi * (hour - 13) / 24)
    moisture += rng.normal(0.0, 0.32, n)

    base_temp = 23.0 + 3.1 * np.sin(2 * np.pi * (hour - 15.5) / 24)
    warm_day = np.where((t_days >= 3) & (t_days < 4), 1.6, 0.0)
    temperature = base_temp + warm_day + rng.normal(0.0, 0.22, n)

    humidity = 58.0 - 1.7 * (temperature - 23.0) + 0.09 * (moisture - 55.0)
    humidity += rng.normal(0.0, 0.9, n)
    humidity = np.clip(humidity, 25.0, 95.0)

    adc = 1023.0 - moisture * 10.23 + rng.normal(0.0, 6.0, n)
    adc = np.clip(np.round(adc), 0, 1023)

    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(START, periods=n, freq=f"{SAMPLE_MINUTES}min"),
            "adc_raw": adc,
            "soil_moisture_pct": np.round(moisture, 2),
            "temperature_c": np.round(temperature, 2),
            "air_humidity_pct": np.round(humidity, 2),
        }
    )
    return frame


def inject_faults(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add sensor spikes and a short dropout, as produced by real hardware."""
    frame = frame.copy()
    spikes = rng.choice(len(frame), size=5, replace=False)
    for i, idx in enumerate(spikes):
        delta = 7.5 if i % 2 == 0 else -6.0
        frame.loc[idx, "soil_moisture_pct"] = round(
            frame.loc[idx, "soil_moisture_pct"] + delta, 2
        )
        frame.loc[idx, "adc_raw"] = int(
            np.clip(frame.loc[idx, "adc_raw"] - delta * 10.23, 0, 1023)
        )

    spike = int(0.62 * len(frame))
    frame.loc[spike, "temperature_c"] = round(frame.loc[spike, "temperature_c"] + 2.6, 2)

    gap = int(0.52 * len(frame))
    frame.loc[gap : gap + 2, ["adc_raw", "soil_moisture_pct"]] = np.nan

    frame["adc_raw"] = frame["adc_raw"].astype("Int64")
    return frame


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = DAYS * STEPS_PER_DAY
    frame = inject_faults(build_frame(rng, n), rng)
    frame.to_csv(RAW_CSV, index=False)
    print(f"rows={len(frame)} cols={list(frame.columns)}")
    print(f"saved -> {RAW_CSV}")
    print(frame.head(3).to_string(index=False))
    print(frame["soil_moisture_pct"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
