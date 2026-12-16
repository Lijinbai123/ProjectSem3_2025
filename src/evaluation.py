"""Shared evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_true - y_pred
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    variance = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual ** 2)) / variance if variance > 0 else float("nan")
    mape = float(np.mean(np.abs(residual) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAPE_pct": round(mape, 3),
    }


def load_norm_params(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def denorm(values, params: dict, column: str):
    low = params[column]["min"]
    high = params[column]["max"]
    return np.asarray(values) * (high - low) + low