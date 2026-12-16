"""Soil-moisture and climate logger for Raspberry Pi.

Hardware
--------
FC-28 soil moisture probe   AO -> MCP3008 CH0 (SPI), DO -> GPIO17 (optional)
DHT22 temperature/humidity   DATA -> GPIO4 (4.7k pull-up to 3V3)
MCP3008                      VDD/DGND -> 3V3/GND, CLK/DIN/DOUT/CS -> GPIO11/10/9/8

Run on the Raspberry Pi:
    python src/sensor_logger.py --interval 30 --days 5 --out data/raw_readings.csv

The output schema matches ``simulate_data.py`` so the preprocessing, analysis
and modelling scripts do not need to know where the data came from.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timedelta
from pathlib import Path

try:  # hardware only: keeps the module importable on a normal PC
    import RPi.GPIO as GPIO
    import adafruit_dht
    import board
    import busio
    from digitalio import DigitalInOut
    from adafruit_mcp3xxx.analog_in import AnalogIn
    from adafruit_mcp3xxx.mcp3008 import MCP3008

    HARDWARE = True
except ImportError:  # pragma: no cover - executed on the development PC
    HARDWARE = False

ADC_MAX = 1023.0
AIR_DRY_ADC = 830.0
WATER_ADC = 330.0


class SensorRig:
    """Thin wrapper around the two sensors."""

    def __init__(self) -> None:
        if not HARDWARE:
            raise RuntimeError(
                "Raspberry Pi libraries not available. "
                "Run this script on the Pi, or use src/simulate_data.py."
            )
        spi = busio.SPI(clock=board.SCK, MISO=board.MISO, MOSI=board.MOSI)
        cs = DigitalInOut(board.D8)
        self.adc = MCP3008(spi, cs)
        self.soil_channel = AnalogIn(self.adc, MCP3008.P0)
        self.dht = adafruit_dht.DHT22(board.D4, use_pulseio=False)

    def read(self) -> tuple[int, float, float, float]:
        adc_value = int(self.soil_channel.value)
        moisture = (AIR_DRY_ADC - adc_value) / (AIR_DRY_ADC - WATER_ADC) * 100.0
        moisture = max(0.0, min(100.0, moisture))

        temperature, humidity = None, None
        for _ in range(3):
            try:
                temperature = float(self.dht.temperature)
                humidity = float(self.dht.humidity)
                break
            except RuntimeError:
                time.sleep(2.0)
        if temperature is None or humidity is None:
            raise RuntimeError("DHT22 read failed")

        return adc_value, round(moisture, 2), round(temperature, 2), round(humidity, 2)

    def close(self) -> None:
        self.dht.exit()
        GPIO.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Log soil moisture and climate data.")
    parser.add_argument("--interval", type=int, default=30, help="minutes between samples")
    parser.add_argument("--days", type=float, default=5.0, help="logging duration in days")
    parser.add_argument(
        "--out", type=Path, default=Path("data/raw_readings.csv"), help="output CSV"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rig = SensorRig()
    deadline = datetime.now() + timedelta(days=args.days)

    new_file = not args.out.exists()
    with args.out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(
                ["timestamp", "adc_raw", "soil_moisture_pct", "temperature_c", "air_humidity_pct"]
            )
            handle.flush()

        while datetime.now() < deadline:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                adc_value, moisture, temperature, humidity = rig.read()
                writer.writerow([stamp, adc_value, moisture, temperature, humidity])
                handle.flush()
                print(f"{stamp} adc={adc_value} soil={moisture}% t={temperature}C rh={humidity}%")
            except RuntimeError as exc:
                writer.writerow([stamp, "", "", "", ""])
                handle.flush()
                print(f"{stamp} read error: {exc}")
            time.sleep(args.interval * 60)

    rig.close()


if __name__ == "__main__":
    main()