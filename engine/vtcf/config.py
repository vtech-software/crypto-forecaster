"""V-tech Crypto Forecaster - settings and paths.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "V-tech Crypto Forecaster"
VERSION = "0.1.0"
COPYRIGHT = "\u00a9 2026 V-tech Software LLC. Licensed under the MIT License."

# Source-Code/engine/vtcf/config.py -> parents[3] = C:\temp\crypto-forecaster
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Data lives outside Source-Code so it never ends up in git.
# Override with the VTCF_DATA_DIR environment variable if needed.
DATA_DIR = Path(os.environ.get("VTCF_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "forecaster.db"

# Every spreadsheet the project creates goes here (C:\temp\crypto-forecaster\Spreadsheets).
SPREADSHEETS_DIR = Path(os.environ.get("VTCF_SPREADSHEETS_DIR", PROJECT_ROOT / "Spreadsheets"))

DEFAULT_QUOTE = "USD"
DEFAULT_INTERVAL = "1h"

# Candle sizes Coinbase supports, in seconds. Hourly is the default;
# daily ("1d") is ready for when longer horizons are switched on.
INTERVALS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}
