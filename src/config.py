from pathlib import Path

ROOT = Path(__file__).parent.parent

DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SIGNALS   = ROOT / "data" / "signals"

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "NFLX", "JPM", "GS",
]

START_DATE = "2020-01-01"
END_DATE   = "2025-01-01"

ZSCORE_WINDOW    = 63
WINSOR_SIGMA     = 3.0
SIGNAL_HORIZONS  = [1, 5, 10, 21]

TRANSACTION_COST_BPS = 10
LONG_SHORT_QUANTILE  = 0.33

# Weights must sum to 1.0.
# earnings set to 0.0 until SEC 8-K tickers match the universe.
# Switch earnings back to 0.5 (and gdelt to 0.5) after running notebook 03+04.
SIGNAL_WEIGHTS = {
    "gdelt":    1.00,
    "earnings": 0.00,
    "reddit":   0.00,
}
