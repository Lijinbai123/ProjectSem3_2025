"""Compare the two models and export the summary table and figure."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import DATA_DIR, FIG_DIR, HORIZON_STEPS, rc_style

MODELS = {
    "Linear regression": DATA_DIR / "metrics_regression.json",
    "LSTM": DATA_DIR / "metrics_lstm.json",
}


def main() -> None:
    payload = {}
    for name, path in MODELS.items():
        with path.open(encoding="utf-8") as handle:
            payload[name] = json.load(handle)

    rows = []
    for name, metrics in payload.items():
        rows.append(
            {
                "Model": name,
                "Parameters": metrics.get("trainable_parameters", "-"),
                "One-step MAE (pp)": metrics["one_step"]["MAE"],
                "One-step RMSE (pp)": metrics["one_step"]["RMSE"],
                "One-step R2": metrics["one_step"]["R2"],
                "12 h MAE (pp)": metrics["trajectory_12h"]["MAE"],
                "12 h RMSE (pp)": metrics["trajectory_12h"]["RMSE"],
                "12 h R2": metrics["trajectory_12h"]["R2"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(DATA_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

    plt = rc_style()
    hours = np.arange(1, HORIZON_STEPS + 1) * 0.5

    fig, ax = plt.subplots(figsize=(8, 4.2))
    colours = {"Linear regression": "#C44E52", "LSTM": "#55A868"}
    for name, metrics in payload.items():
        ax.plot(hours, metrics["per_horizon_mae"], marker="o", ms=3.5, lw=1.6,
                color=colours[name], label=name)
    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("Mean absolute error (percentage points)")
    ax.set_title("Forecast error grows with the horizon")
    ax.set_xticks(np.arange(0, 13, 2))
    ax.legend(frameon=False)
    path = FIG_DIR / "11_error_vs_horizon.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"figure -> {path}")


if __name__ == "__main__":
    main()