"""Lightweight LSTM for periodic soil-moisture prediction.

Architecture
------------
One LSTM layer (24 hidden units, 1752 trainable parameters) reads a sliding
window of 12 samples
(6 hours) with three input channels (soil moisture, temperature, air
humidity).  A fully connected head emits the whole 12-hour trajectory in a
single forward pass (24 values at 30-minute resolution).

Learning target
---------------
The soil-moisture level is strongly non-stationary: it falls monotonically
from about 67 % to 42 % during the five dry days, so a network trained on raw
levels mostly memorises the training range and cannot extrapolate below it.
The network therefore predicts the *change* relative to the last observed
sample (in units of 10 percentage points) and the level is reconstructed as

    moisture(t + h) = moisture(t) + 10 * delta_hat(h)

This is a standard de-trending trick for recurrent forecasters and keeps the
target stationary and centred around zero.

The network has roughly 1.8 thousand trainable parameters, small enough to run
on a Raspberry Pi 4 without a GPU.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import (
    CLEAN_CSV,
    DATA_DIR,
    FIG_DIR,
    HORIZON_STEPS,
    LSTM_EPOCHS,
    LSTM_HIDDEN,
    LSTM_LR,
    LSTM_WINDOW,
    ROOT,
    SEED,
    TRAIN_RATIO,
    rc_style,
)
from evaluation import denorm, load_norm_params, regression_metrics

COLUMNS = ["soil_moisture_pct", "temperature_c", "air_humidity_pct"]
DELTA_SCALE = 10.0


class SoilLSTM(nn.Module):
    def __init__(self, hidden: int = LSTM_HIDDEN, out_steps: int = HORIZON_STEPS) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, out_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


def make_windows(norm: np.ndarray, soil_pp: np.ndarray, window: int, horizon: int):
    x, y, base = [], [], []
    for start in range(window - 1, len(norm) - horizon):
        x.append(norm[start - window + 1 : start + 1])
        y.append((soil_pp[start + 1 : start + 1 + horizon] - soil_pp[start]) / DELTA_SCALE)
        base.append(soil_pp[start])
    return (
        np.asarray(x, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(base, dtype=np.float32),
    )


def train_model(x_train: np.ndarray, y_train: np.ndarray, epochs: int):
    """Mini-batch Adam with early stopping on a chronological validation slice."""
    torch.manual_seed(SEED)
    model = SoilLSTM()
    optimiser = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    criterion = nn.MSELoss()

    val_size = max(12, int(0.2 * len(x_train)))
    x_fit, y_fit = x_train[:-val_size], y_train[:-val_size]
    x_val = torch.from_numpy(x_train[-val_size:])
    y_val = torch.from_numpy(y_train[-val_size:])

    x_tensor = torch.from_numpy(x_fit)
    y_tensor = torch.from_numpy(y_fit)
    generator = torch.Generator().manual_seed(SEED)
    batch_size = 16

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    patience = 40
    history = []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x_tensor), generator=generator)
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            optimiser.zero_grad()
            loss = criterion(model(x_tensor[idx]), y_tensor[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            epoch_loss += float(loss.item()) * len(idx)
        history.append(epoch_loss / len(x_tensor))

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_val), y_val).item())
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= patience:
            print(f"early stop at epoch {epoch + 1} (best epoch {best_epoch}, val mse {best_loss:.6f})")
            break

    model.load_state_dict(best_state)
    print(f"best epoch {best_epoch}, validation mse {best_loss:.6f}")
    return model, history, best_epoch


@torch.no_grad()
def predict_windows(model: SoilLSTM, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    model.eval()
    deltas = model(torch.from_numpy(x)).numpy()
    return base[:, None] + DELTA_SCALE * deltas


def main() -> None:
    frame = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"]).set_index("timestamp")
    params = load_norm_params(DATA_DIR / "norm_params.json")
    soil_pp = frame["soil_moisture_pct"].to_numpy()

    norm = np.column_stack(
        [
            (frame[column].to_numpy() - params[column]["min"])
            / (params[column]["max"] - params[column]["min"])
            for column in COLUMNS
        ]
    )

    x_all, y_all, base_all = make_windows(norm, soil_pp, LSTM_WINDOW, HORIZON_STEPS)
    split = int(len(x_all) * TRAIN_RATIO)
    x_train, x_test = x_all[:split], x_all[split:]
    y_train, y_test = y_all[:split], y_all[split:]
    base_test = base_all[split:]

    model, loss_history, best_epoch = train_model(x_train, y_train, LSTM_EPOCHS)
    predictions = predict_windows(model, x_test, base_test)

    anchor_positions = np.arange(LSTM_WINDOW - 1, len(frame) - HORIZON_STEPS)
    anchor_index = frame.index[anchor_positions]
    test_anchor_index = anchor_index[split:]

    truth = np.column_stack(
        [soil_pp[anchor_positions[split:] + h] for h in range(1, HORIZON_STEPS + 1)]
    )

    one_step = regression_metrics(truth[:, 0], predictions[:, 0])
    trajectory = regression_metrics(truth.ravel(), predictions.ravel())
    per_horizon_mae = np.abs(truth - predictions).mean(axis=0)

    n_params = sum(p.numel() for p in model.parameters())
    results = {
        "model": "LSTM (1 layer, 24 hidden units, window 12, 24 outputs, delta target)",
        "trainable_parameters": int(n_params),
        "train_windows": int(len(x_train)),
        "best_epoch": int(best_epoch),
        "test_windows": int(len(x_test)),
        "one_step": one_step,
        "trajectory_12h": trajectory,
        "per_horizon_mae": [round(float(v), 4) for v in per_horizon_mae],
    }
    with (DATA_DIR / "metrics_lstm.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    weights_dir = ROOT / "models"
    weights_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), weights_dir / "lstm_soil.pt")

    print(f"train_windows={len(x_train)} test_windows={len(x_test)} params={n_params}")
    print("one-step       :", one_step)
    print("12h trajectory :", trajectory)
    print("MAE by horizon :", np.round(per_horizon_mae[::4], 3))

    plt = rc_style()

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(loss_history, color="#4C72B0", lw=1.6)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE")
    ax.set_title(f"LSTM training curve (early stopping at epoch {best_epoch})")
    path = FIG_DIR / "08_lstm_loss.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(test_anchor_index, truth[:, 0], color="#4C72B0", lw=1.5, label="Measured")
    ax.plot(test_anchor_index, predictions[:, 0], color="#55A868", lw=1.2, ls="--",
            label="Predicted (30 min ahead)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title(
        f"LSTM on the hold-out block (MAE = {one_step['MAE']:.2f} pp, R2 = {one_step['R2']:.3f})"
    )
    ax.legend(frameon=False, loc="upper right")
    path = FIG_DIR / "09_lstm_test.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")

    anchor_time = test_anchor_index[0]
    anchor_pos = int(frame.index.get_indexer([anchor_time])[0])
    future_index = frame.index[anchor_pos + 1 : anchor_pos + 1 + HORIZON_STEPS]
    history = frame.iloc[max(0, anchor_pos - 47) : anchor_pos + 1]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(history.index, history["soil_moisture_pct"], color="#4C72B0", lw=1.5,
            label="Measured (history)")
    ax.plot(future_index, truth[0], color="#4C72B0", lw=1.5, ls=":", label="Measured (next 12 h)")
    ax.plot(future_index, predictions[0], color="#55A868", lw=2.0, label="12-hour forecast")
    ax.axvline(anchor_time, color="#555555", lw=1.0, ls="--")
    ax.set_xlabel("Time")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title(
        "LSTM 12-hour forecast issued at the start of the hold-out block "
        f"(mean MAE over the 24 steps = {trajectory['MAE']:.2f} pp)"
    )
    ax.legend(frameon=False, loc="upper right")
    path = FIG_DIR / "10_lstm_forecast12h.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


if __name__ == "__main__":
    main()
