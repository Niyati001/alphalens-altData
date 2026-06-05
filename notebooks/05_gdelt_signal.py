"""
05_gdelt_signal.py
------------------
Full GDELT collection + rolling z-score normalisation.

Two modes controlled by COLLECT_FULL_RANGE below:
  False (default) — load whatever checkpoint parquets already exist,
                    normalise, and save. Fast; lets you verify the
                    pipeline before the long network run.
  True            -- collect the full START_DATE to END_DATE range from
                    GDELT (~40 min for 5 years), then normalise.

Output:
  data/signals/gdelt_signal_norm.parquet
  Wide DataFrame: index=date (trading days), columns=tickers,
                  values=rolling z-scored tone (winsorised ±3σ).

Run:
  py notebooks/05_gdelt_signal.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.collectors.gdelt import GDELTCollector
from src.config import (
    DATA_RAW, DATA_SIGNALS,
    TICKERS, START_DATE, END_DATE,
    ZSCORE_WINDOW, WINSOR_SIGMA,
)

# ---------------------------------------------------------------------------
# CONFIG — set True for the full 5-year collection run
# ---------------------------------------------------------------------------
COLLECT_FULL_RANGE = True


# ---------------------------------------------------------------------------
# Step 1: Load existing checkpoint parquets
# ---------------------------------------------------------------------------
def load_checkpoints(gdelt_path: Path) -> pd.DataFrame:
    """Load all daily checkpoint parquets written by collect_range()."""
    chunks = sorted(gdelt_path.glob("gdelt_2*.parquet"))

    if not chunks:
        # Fall back to the aggregated raw file if it exists
        raw_path = gdelt_path / "gdelt_raw.parquet"
        if raw_path.exists():
            df = pd.read_parquet(raw_path)
            df["date"] = pd.to_datetime(df["date"])
            print(f"  Loaded gdelt_raw.parquet: {len(df)} records")
            return df
        return pd.DataFrame(columns=["date", "ticker", "tone"])

    frames = []
    for f in chunks:
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Loaded {len(chunks)} checkpoint files: {len(combined)} records")
    return combined


# ---------------------------------------------------------------------------
# Step 2: Collect full range (optional)
# ---------------------------------------------------------------------------
def collect_full(gdelt_path: Path) -> pd.DataFrame:
    """Fetch GDELT for the full date range configured in src/config.py."""
    print(f"\nCollecting GDELT from {START_DATE} to {END_DATE}...")
    print("  This takes ~40 minutes. Progress is checkpointed daily.\n")

    gdelt_path.mkdir(parents=True, exist_ok=True)
    collector = GDELTCollector()

    records = collector.collect_range(
        start_date  = START_DATE,
        end_date    = END_DATE,
        output_path = gdelt_path,
    )

    if not records.empty:
        records.to_parquet(gdelt_path / "gdelt_raw.parquet", index=False)
        print(f"\nSaved combined raw: gdelt_raw.parquet ({len(records)} records)")

    return records


# ---------------------------------------------------------------------------
# Step 3: Aggregate to wide daily (dates × tickers)
# ---------------------------------------------------------------------------
def aggregate_daily(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame()

    daily = (
        records
        .groupby(["date", "ticker"])["tone"]
        .mean()
        .reset_index(name="mean_tone")
    )

    wide = daily.pivot(index="date", columns="ticker", values="mean_tone")
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()
    wide.columns.name = None

    # Ensure all configured tickers are present (fill missing with NaN)
    for t in TICKERS:
        if t not in wide.columns:
            wide[t] = np.nan

    return wide[TICKERS]


# ---------------------------------------------------------------------------
# Step 4: Align to trading calendar from price data
# ---------------------------------------------------------------------------
def align_to_trading_calendar(wide: pd.DataFrame) -> pd.DataFrame:
    prices_path = DATA_RAW / "prices" / "stock_prices.parquet"
    if not prices_path.exists():
        print("  WARNING: stock_prices.parquet not found — skipping calendar alignment.")
        return wide

    prices = pd.read_parquet(prices_path)
    # Handle multi-level columns from yfinance if present
    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices["Close"] if "Close" in prices.columns.get_level_values(0) else prices
    trading_cal = prices.index

    aligned = wide.reindex(trading_cal).ffill(limit=3)
    print(f"  Aligned to {len(trading_cal)} trading days (ffill limit=3)")
    return aligned


# ---------------------------------------------------------------------------
# Step 5: Rolling z-score normalisation
# ---------------------------------------------------------------------------
def rolling_zscore(df: pd.DataFrame, window: int = 63, min_periods: int = 3) -> pd.DataFrame:
    roll_mean = df.rolling(window, min_periods=min_periods).mean()
    roll_std  = df.rolling(window, min_periods=min_periods).std()
    z = (df - roll_mean) / roll_std.replace(0, np.nan)
    return z.clip(-WINSOR_SIGMA, WINSOR_SIGMA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens — GDELT Signal (Collection + Normalisation)")
    print("=" * 60)

    gdelt_path = DATA_RAW / "gdelt"
    gdelt_path.mkdir(parents=True, exist_ok=True)
    DATA_SIGNALS.mkdir(parents=True, exist_ok=True)

    # 1. Load or collect
    print("\nStep 1: Loading existing GDELT data...")
    records = load_checkpoints(gdelt_path)

    if COLLECT_FULL_RANGE or records.empty:
        records = collect_full(gdelt_path)

    if records.empty:
        print("\nERROR: No GDELT records available.")
        print("Set COLLECT_FULL_RANGE = True to fetch from the internet,")
        print("or run notebooks/02_gdelt_test.py first.")
        sys.exit(1)

    # Coverage report
    n_days    = records["date"].nunique()
    n_tickers = records["ticker"].nunique()
    date_min  = records["date"].min().date()
    date_max  = records["date"].max().date()
    print(f"\n  Coverage: {n_days} days  |  {n_tickers} tickers")
    print(f"  Range   : {date_min} to {date_max}")
    print(f"  Tickers : {sorted(records['ticker'].unique())}")

    # 2. Aggregate to wide daily
    print("\nStep 2: Aggregating to wide daily format...")
    wide = aggregate_daily(records)
    print(f"  Wide signal shape: {wide.shape}")

    # 3. Align to trading calendar
    print("\nStep 3: Aligning to trading calendar...")
    wide = align_to_trading_calendar(wide)

    # 4. Normalise
    print("\nStep 4: Applying rolling z-score normalisation...")
    # min_periods scales to data density: full run uses 21, sparse test uses 3
    data_days = wide.notna().any(axis=1).sum()
    min_p = max(3, min(21, data_days - 1))
    norm = rolling_zscore(wide, window=ZSCORE_WINDOW, min_periods=min_p)
    non_null = norm.notna().sum().sum()
    print(f"  Non-null values: {non_null} (min_periods={min_p})")
    if non_null > 0:
        print(f"  Score range    : {norm.min().min():.2f} to {norm.max().max():.2f}")
    else:
        print("  WARNING: All z-scores are NaN. Need more data (>=min_periods days).")
        print("           Set COLLECT_FULL_RANGE=True to fetch the full range.")

    # 5. Save
    out_path = DATA_SIGNALS / "gdelt_signal_norm.parquet"
    norm.to_parquet(out_path)
    print(f"\nSaved: {out_path.relative_to(ROOT)}")

    # Summary table
    print("\nMean normalised tone by ticker (over available dates):")
    summary = norm.mean().round(3).to_frame("mean_z")
    summary["n_obs"] = norm.notna().sum()
    print(summary.sort_values("mean_z", ascending=False).to_string())

    print()
    print("=" * 60)
    if COLLECT_FULL_RANGE:
        print("STATUS: Full range collected and normalised.")
    else:
        print("STATUS: Normalised from existing checkpoints.")
        print()
        print("  Signal covers only the dates already collected.")
        print("  For IC/Fama-MacBeth, set COLLECT_FULL_RANGE = True")
        print("  and re-run to fetch the full 2020-2025 range (~40 min).")
    print()
    print("Next: py notebooks/06_signal_construction.py")
    print("=" * 60)
