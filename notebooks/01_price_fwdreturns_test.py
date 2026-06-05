import yfinance as yf

TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "NVDA",
    "META",
    "TSLA",
    "NFLX",
    "JPM",
    "GS"
]

prices = yf.download(
    TICKERS,
    start="2020-01-01",
    end="2025-01-01",
    auto_adjust=True
)

from pathlib import Path

# Create folders
Path("data/raw/prices").mkdir(
    parents=True,
    exist_ok=True
)

# Save prices
prices.to_parquet(
    "data/raw/prices/stock_prices.parquet"
)

# Forward returns
returns = prices.pct_change()

fwd_1d = returns.shift(-1)
fwd_5d = prices.pct_change(5).shift(-5)
fwd_21d = prices.pct_change(21).shift(-21)

fwd_1d.to_parquet(
    "data/raw/prices/fwd_returns_1d.parquet"
)

fwd_5d.to_parquet(
    "data/raw/prices/fwd_returns_5d.parquet"
)

fwd_21d.to_parquet(
    "data/raw/prices/fwd_returns_21d.parquet"
)

print("Saved all datasets successfully.")