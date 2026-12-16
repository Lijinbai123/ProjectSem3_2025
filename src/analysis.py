"""Descriptive statistics and time-series visualisation."""

from __future__ import annotations

import pandas as pd

from config import CLEAN_CSV, DATA_DIR, FIG_DIR, SERIES, rc_style

LABELS = {
    "soil_moisture_pct": "Soil moisture (%)",
    "temperature_c": "Temperature (degC)",
    "air_humidity_pct": "Air humidity (%)",
}


def describe(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in SERIES:
        series = frame[column]
        rows.append(
            {
                "Variable": column,
                "Count": int(series.count()),
                "Mean": round(series.mean(), 2),
                "Std. dev.": round(series.std(), 2),
                "Min": round(series.min(), 2),
                "Median": round(series.median(), 2),
                "Max": round(series.max(), 2),
                "Range": round(series.max() - series.min(), 2),
            }
        )
    return pd.DataFrame(rows)


def daily_summary(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame["soil_moisture_pct"].resample("D").agg(["mean", "min", "max", "count"])
    grouped["drop_vs_previous_day"] = grouped["mean"].diff().round(2)
    grouped.columns = ["daily_mean", "daily_min", "daily_max", "samples", "change_vs_prev_day"]
    return grouped.round(2)


def plot_soil(frame: pd.DataFrame) -> None:
    plt = rc_style()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(frame.index, frame["soil_moisture_pct"], color="#4C72B0", lw=1.6)
    for day, group in frame.groupby(frame.index.date):
        ax.annotate(
            f"{group['soil_moisture_pct'].mean():.1f}%",
            xy=(group.index[len(group) // 2], group["soil_moisture_pct"].mean()),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#333333",
        )
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("Soil moisture trend over five days without watering (daily mean annotated)")
    path = FIG_DIR / "04_soil_trend.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


def plot_climate(frame: pd.DataFrame) -> None:
    plt = rc_style()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(frame.index, frame["temperature_c"], color="#DD8452", lw=1.3, label="Temperature")
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (degC)", color="#DD8452")
    ax.tick_params(axis="y", labelcolor="#DD8452")

    twin = ax.twinx()
    twin.plot(frame.index, frame["air_humidity_pct"], color="#55A868", lw=1.3, label="Air humidity")
    twin.set_ylabel("Air humidity (%)", color="#55A868")
    twin.tick_params(axis="y", labelcolor="#55A868")
    twin.grid(False)

    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper right", frameon=False)
    ax.set_title("Diurnal temperature and air-humidity cycles")
    path = FIG_DIR / "05_temp_humidity.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


def main() -> None:
    frame = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"]).set_index("timestamp")

    stats = describe(frame)
    stats.to_csv(DATA_DIR / "descriptive_stats.csv", index=False)
    print(stats.to_string(index=False))

    daily = daily_summary(frame)
    daily.to_csv(DATA_DIR / "daily_summary.csv")
    print()
    print(daily.to_string())

    plot_soil(frame)
    plot_climate(frame)


if __name__ == "__main__":
    main()
