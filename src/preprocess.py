"""Clean, denoise and normalise the raw sensor log.

Pipeline
--------
1. flag outliers with a Hampel filter (rolling median + MAD, threshold floor
   4x the robust step noise of each channel, never below 2 pp),
2. rebuild a strict 30-minute time index and interpolate every hole,
3. denoise with a 3-sample median filter followed by a 5-sample moving average,
4. min-max scale every channel to [0, 1] and store the scaling parameters.

Flagging outliers *before* interpolation matters: a spike that sits right
after a dropout would otherwise be used as an interpolation endpoint and turn
a short gap into a spurious V-shaped dip.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import CLEAN_CSV, FIG_DIR, NORM_CSV, RAW_CSV, SAMPLE_MINUTES, SERIES, rc_style

HAMPEL_WINDOW = 7
HAMPEL_SIGMA = 3.0
HAMPEL_FLOOR = 2.0
MEDIAN_WINDOW = 3
MA_WINDOW = 5


def load_raw() -> pd.DataFrame:
    frame = pd.read_csv(RAW_CSV, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp").set_index("timestamp")
    return frame


def flag_outliers(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Hampel filter: a sample is an outlier if it deviates from the rolling
    median by more than ``HAMPEL_SIGMA`` robust standard deviations. The
    threshold floor is scaled per channel from its own 30-minute step noise, so
    that the slow diurnal swing of the air channels is not mistaken for spikes.
    """
    frame = frame.copy()
    counts = {}
    masks = {}
    for column in SERIES:
        step = 1.4826 * float(np.median(np.abs(np.diff(frame[column].dropna()))))
        floor = max(HAMPEL_FLOOR, 4.0 * step)
        median = frame[column].rolling(HAMPEL_WINDOW, center=True, min_periods=1).median()
        mad = (frame[column] - median).abs().rolling(
            HAMPEL_WINDOW, center=True, min_periods=1
        ).median()
        threshold = (HAMPEL_SIGMA * 1.4826 * mad).clip(lower=floor)
        mask = (frame[column] - median).abs() > threshold
        counts[column] = int(mask.sum())
        masks[column] = mask.fillna(False)
        frame.loc[mask, column] = np.nan
    return frame, counts, masks


def regularise(frame: pd.DataFrame) -> pd.DataFrame:
    """Force a fixed sampling grid and interpolate the holes."""
    freq = f"{SAMPLE_MINUTES}min"
    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq=freq)
    frame = frame.reindex(full_index)
    frame.index.name = "timestamp"

    missing = int(frame["soil_moisture_pct"].isna().sum())
    for column in SERIES + ["adc_raw"]:
        frame[column] = frame[column].astype("float64").interpolate(
            method="time", limit_direction="both"
        )
    print(f"grid: {len(frame)} samples @ {SAMPLE_MINUTES} min; repaired samples: {missing}")
    return frame


def denoise(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.copy()

    # 1) median filter removes residual isolated spikes without flattening the trend
    median = clean["soil_moisture_pct"].rolling(MEDIAN_WINDOW, center=True, min_periods=1).median()
    clean["soil_median"] = median

    # 2) moving average smooths the remaining measurement noise
    clean["soil_smoothed"] = median.rolling(MA_WINDOW, center=True, min_periods=1).mean()
    clean["soil_moisture_pct"] = clean["soil_smoothed"]

    for column in ("temperature_c", "air_humidity_pct"):
        clean[column] = clean[column].rolling(MA_WINDOW, center=True, min_periods=1).mean()

    return clean


def normalise(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    params = {}
    norm = pd.DataFrame(index=frame.index)
    for column in SERIES:
        low, high = float(frame[column].min()), float(frame[column].max())
        span = high - low if high > low else 1.0
        norm[column] = (frame[column] - low) / span
        params[column] = {"min": low, "max": high}
    return norm, params


def plot_raw(raw: pd.DataFrame) -> None:
    from matplotlib.patches import Patch

    plt = rc_style()
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    labels = ["Soil moisture (%)", "Temperature (degC)", "Air humidity (%)"]

    for ax, column, label in zip(axes, SERIES, labels):
        ax.plot(raw.index, raw[column], color="#4C72B0", lw=1.0)
        for stamp in raw.index[raw[column].isna()]:
            ax.axvspan(
                stamp - pd.Timedelta(minutes=SAMPLE_MINUTES / 2),
                stamp + pd.Timedelta(minutes=SAMPLE_MINUTES / 2),
                color="#C44E52",
                alpha=0.45,
                lw=0,
            )
        ax.set_ylabel(label)

    axes[0].legend(
        handles=[
            plt.Line2D([], [], color="#4C72B0", lw=1.2, label="raw"),
            Patch(color="#C44E52", alpha=0.45, label="missing or rejected sample"),
        ],
        loc="upper right",
        frameon=False,
    )
    axes[-1].set_xlabel("Time")
    fig.suptitle("Raw sensor log over five days without watering", y=0.995)
    path = FIG_DIR / "01_raw_series.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


def plot_denoise(
    raw: pd.DataFrame, grid: pd.DataFrame, clean: pd.DataFrame, masks: dict
) -> None:
    plt = rc_style()
    window = slice(0, 2 * 48 + 1)
    soil = raw["soil_moisture_pct"].iloc[window]
    kept = soil.notna()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(raw.index[window][kept], soil[kept],
            color="#B0B0B0", lw=1.0, marker="o", ms=2.5, label="raw sample")
    rejected = masks["soil_moisture_pct"].iloc[window]
    ax.scatter(raw.index[window][rejected], soil[rejected], marker="x", s=45,
               color="#C44E52", label="rejected by Hampel filter", zorder=5)
    ax.plot(clean.index[window], clean["soil_median"].iloc[window],
            color="#DD8452", lw=1.2, label="median filter (k=3)")
    ax.plot(clean.index[window], clean["soil_smoothed"].iloc[window],
            color="#4C72B0", lw=1.8, label="median + moving average (k=5)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("Effect of the two-stage denoising filter (first two days)")
    ax.legend(frameon=False, loc="upper right")
    path = FIG_DIR / "02_denoise_soil.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


def plot_normalised(norm: pd.DataFrame) -> None:
    plt = rc_style()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    styles = {
        "soil_moisture_pct": ("#4C72B0", "Soil moisture"),
        "temperature_c": ("#DD8452", "Temperature"),
        "air_humidity_pct": ("#55A868", "Air humidity"),
    }
    for column, (colour, label) in styles.items():
        ax.plot(norm.index, norm[column], color=colour, lw=1.4, label=label)
    ax.set_xlabel("Time")
    ax.set_ylabel("Normalised value [0, 1]")
    ax.set_title("Min-max normalised sensor channels")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    path = FIG_DIR / "03_normalized_series.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


def main() -> None:
    raw = load_raw()
    flagged, counts, masks = flag_outliers(raw)
    print("outliers flagged by the Hampel filter:", counts)

    raw_grid = regularise(flagged)
    clean = denoise(raw_grid)
    clean_out = clean[SERIES].round(3)
    clean_out.to_csv(CLEAN_CSV, index_label="timestamp")
    print(f"saved -> {CLEAN_CSV}")

    norm, params = normalise(clean_out)
    norm.round(5).to_csv(NORM_CSV, index_label="timestamp")
    with (CLEAN_CSV.parent / "norm_params.json").open("w", encoding="utf-8") as handle:
        json.dump(params, handle, indent=2)
    print(f"saved -> {NORM_CSV}")

    plot_raw(raw_grid)
    plot_denoise(raw, raw_grid, clean, masks)
    plot_normalised(norm)

    largest = (raw_grid["soil_moisture_pct"] - clean_out["soil_moisture_pct"]).abs().max()
    roughness_raw = raw_grid["soil_moisture_pct"].diff().abs().mean()
    roughness_clean = clean_out["soil_moisture_pct"].diff().abs().mean()
    print(f"largest correction: {largest:.2f} pp")
    print(f"mean |first difference|: raw {roughness_raw:.3f} -> clean {roughness_clean:.3f}")


if __name__ == "__main__":
    main()