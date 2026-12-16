"""Shared configuration for the ProjectSem3 pipeline."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

RAW_CSV = DATA_DIR / "raw_readings.csv"
CLEAN_CSV = DATA_DIR / "processed_readings.csv"
NORM_CSV = DATA_DIR / "normalized_readings.csv"

SAMPLE_MINUTES = 30
SAMPLE_HZ = 60 // SAMPLE_MINUTES
STEPS_PER_DAY = 24 * SAMPLE_HZ
FORECAST_HOURS = 12
HORIZON_STEPS = FORECAST_HOURS * SAMPLE_HZ
TRAIN_RATIO = 0.70

LSTM_WINDOW = 12
LSTM_EPOCHS = 300
LSTM_HIDDEN = 16
LSTM_LR = 0.01
SEED = 42

SERIES = ["soil_moisture_pct", "temperature_c", "air_humidity_pct"]

DPI = 200
FIGSIZE = (10, 4.2)


def rc_style():
    """Consistent, print-friendly matplotlib style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.autolayout": True,
        }
    )
    return plt
