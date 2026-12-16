"""Run the whole analysis pipeline on a PC (simulated five-day log)."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

STAGES = [
    "simulate_data.py",
    "preprocess.py",
    "analysis.py",
    "model_regression.py",
    "model_lstm.py",
    "compare_models.py",
]


def main() -> None:
    for name in STAGES:
        print(f"\n=== {name} ===")
        runpy.run_path(str(SRC / name), run_name="__main__")


if __name__ == "__main__":
    main()