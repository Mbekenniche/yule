from datetime import date
from pathlib import Path

# Yahoo Finance tickers of the studied companies, with their display names.
TICKERS = {
    "NESN.SW": "Nestlé",
    "UBSG.SW": "UBS",
    "NOVN.SW": "Novartis",
    "ZURN.SW": "Zurich Insurance",
}

# Exogenous input of the NARX model: the Cboe Volatility Index.
VIX = "^VIX"

# Study window, both bounds included.
DATE_START = date(2016, 10, 1)
DATE_END = date(2026, 9, 30)

# Test period: the last 12 months of the window.
TEST_START = date(2025, 10, 1)

# Three levels up from src/yule/config.py.
ROOT_DIR = Path(__file__).resolve().parents[2]

# Anchored to the project root, so the command works from any directory.
PATH_DATA = ROOT_DIR / "data" / "raw"

# Figures drawn by python -m yule.figures.
FIGURES_DIR = ROOT_DIR / "figures"
