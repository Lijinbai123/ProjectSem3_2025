"""Linear-regression baseline for soil-moisture prediction.

Design
------
Instead of a recursive one-step model (which drifts when fed its own output),
a *direct multi-horizon* strategy is used: for every horizon h = 1 ... 24
(30 min ... 12 h) an independent ridge-free linear model is fitted on

    features(i) = soil[i-6 .. i] + temperature[i] + air humidity[i]

and predicts ``soil[i+h]``.  This is the textbook cure for error accumulation
in multi-step forecasting and it produces a stable 12-hour trajectory from a
single observation window.

Reported metrics
----------------
* one-step (h = 1) accuracy on the hold-out block,
* 12-hour trajectory accuracy (all 24 horizons together),
* per-horizon MAE, exported for the model-comparison figure.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLEAN_CSV, DATA_DIR, FIG_DIR, HORIZON_STEPS, TRAIN_RATIO, rc_style
from evaluation import regression_metrics

LAGS = 6


def build_dataset(frame: pd.DataFrame, horizon: int):
    """Return features, a (n, horizon) target matrix and the anchor timestamps."""
    n = len(frame)
    soil = frame["soil_moisture_pct"].to_numpy()
    temperature = frame["temperature_c"].to_numpy()
    humidity = frame["air_humidity_pct"].to_numpy()

    starts = np.arange(LAGS, n - horizon)
    features = np.column_stack(
        [soil[starts - lag] for lag in range(LAGS, -1, -1)] + [temperature[starts], humidity[starts]]
    )
    targets = np.column_stack([soil[starts + h] for h in range(1, horizon + 1)])
    return features, targets, frame.index[starts]


def main() -> None:
    frame = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"]).set_index("timestamp")
    features, targets, anchor_index = build_dataset(frame, HORIZON_STEPS)

    split = int(len(features) * TRAIN_RATIO)
    x_train, x_test = features[:split], features[split:]
    y_train, y_test = targets[:split], targets[split:]

    predictions = np.zeros_like(y_test)
    for h in range(HORIZON_STEPS):
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(x_train, y_train[:, h])
        predictions[:, h] = model.predict(x_test)

    one_step = regression_metrics(y_test[:, 0], predictions[:, 0])
    trajectory = regression_metrics(y_test.ravel(), predictions.ravel())
    per_horizon_mae = np.abs(y_test - predictions).mean(axis=0)

    results = {
        "model": "Direct multi-horizon linear regression (AR-7 + temperature + humidity)",
        "train_windows": int(len(x_train)),
        "test_windows": int(len(x_test)),
        "one_step": one_step,
        "trajectory_12h": trajectory,
        "per_horizon_mae": [round(float(v), 4) for v in per_horizon_mae],
    }
    with (DATA_DIR / "metrics_regression.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(f"train_windows={len(x_train)} test_windows={len(x_test)}")
    print("one-step       :", one_step)
    print("12h trajectory :", trajectory)
    print("MAE by horizon :", np.round(per_horizon_mae[::4], 3))

    plt = rc_style()

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(anchor_index[split:], y_test[:, 0], color="#4C72B0", lw=1.5, label="Measured")
    ax.plot(anchor_index[split:], predictions[:, 0], color="#C44E52", lw=1.2, ls="--",
            label="Predicted (30 min ahead)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title(
        f"Linear regression on the hold-out block (MAE = {one_step['MAE']:.2f} pp, "
        f"R2 = {one_step['R2']:.3f})"
    )
    ax.legend(frameon=False, loc="upper right")
    path = FIG_DIR / "06_regression_test.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")

    anchor = 0
    future_index = frame.index[
        np.where(frame.index == anchor_index[split + anchor])[0][0] + 1 :
        np.where(frame.index == anchor_index[split + anchor])[0][0] + 1 + HORIZON_STEPS
    ]
    history = frame.loc[: anchor_index[split + anchor]].iloc[-48:]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(history.index, history["soil_moisture_pct"], color="#4C72B0", lw=1.5,
            label="Measured (history)")
    ax.plot(future_index, y_test[anchor], color="#4C72B0", lw=1.5, ls=":",
            label="Measured (next 12 h)")
    ax.plot(future_index, predictions[anchor], color="#DD8452", lw=2.0,
            label="12-hour forecast")
    ax.axvline(anchor_index[split + anchor], color="#555555", lw=1.0, ls="--")
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title(
        "Direct 12-hour forecast issued at the start of the hold-out block "
        f"(mean MAE over the 24 steps = {trajectory['MAE']:.2f} pp)"
    )
    ax.legend(frameon=False, loc="upper right")
    path = FIG_DIR / "07_regression_forecast12h.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


if __name__ == "__main__":
    main()