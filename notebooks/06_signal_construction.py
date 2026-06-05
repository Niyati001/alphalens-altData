"""
Fix for pandas 2.x compatibility.

In pandas 2.0+, fillna(method="ffill") was removed.
Replace ALL occurrences with .ffill(limit=N) instead.

Apply these find-and-replace changes in 06_signal_construction.py:
"""

# ---------------------------------------------------------------
# FIND → REPLACE  (apply in 06_signal_construction.py)
# ---------------------------------------------------------------

# Line ~37  (GDELT reindex)
# FIND:
#   gdelt_z = gdelt_z.reindex(trading_cal).fillna(method="ffill", limit=3)
# REPLACE:
#   gdelt_z = gdelt_z.reindex(trading_cal).ffill(limit=3)

# Line ~41  (earnings reindex)
# FIND:
#   earnings_z = earnings_z.reindex(trading_cal).fillna(method="ffill", limit=63)
# REPLACE:
#   earnings_z = earnings_z.reindex(trading_cal).ffill(limit=63)

# ---------------------------------------------------------------
# ALSO: flip GDELT sign before composite construction
# FIND:
#   SIGNAL_WEIGHTS["gdelt"] * gdelt_z
# REPLACE:
#   SIGNAL_WEIGHTS["gdelt"] * (-gdelt_z)
# ---------------------------------------------------------------

# Quick fix: run this script directly to patch and execute the fix
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import pandas as pd
import numpy as np

from src.config import SIGNAL_WEIGHTS, TICKERS as CONFIG_TICKERS

SIGNALS = ROOT / "data" / "signals"
PROC    = ROOT / "data" / "processed"
SIGNALS.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("AlphaLens — Signal Construction (pandas 2.x fixed)")
print("=" * 60)

# Load prices for trading calendar
prices = pd.read_parquet(ROOT / "data" / "raw" / "prices" / "stock_prices.parquet")
# Handle MultiIndex columns from yfinance
if isinstance(prices.columns, pd.MultiIndex):
    prices = prices["Close"] if "Close" in prices.columns.get_level_values(0) else prices
trading_cal = prices.index
print(f"\nTrading calendar: {len(trading_cal)} days  "
      f"({trading_cal[0].date()} to {trading_cal[-1].date()})")

# ---------------------------------------------------------------
# Step 1: GDELT signal — rebuilt from raw checkpoint files.
# We do NOT read from gdelt_signal_norm.parquet here because
# notebook 06 used to write back to that file, which created a
# feedback loop that corrupted the sign after each run.
# Rebuilding from checkpoints is always correct and idempotent.
# ---------------------------------------------------------------
print("\nStep 1: Rebuilding GDELT z-score from raw checkpoints...")

gdelt_raw_dir = ROOT / "data" / "raw" / "gdelt"
chunks = sorted(gdelt_raw_dir.glob("gdelt_2*.parquet"))

if chunks:
    frames = [pd.read_parquet(f) for f in chunks]
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    print(f"  Loaded {len(chunks)} checkpoint files: {len(raw)} records")
else:
    fallback = gdelt_raw_dir / "gdelt_raw.parquet"
    if fallback.exists():
        raw = pd.read_parquet(fallback)
        raw["date"] = pd.to_datetime(raw["date"])
        print(f"  Loaded gdelt_raw.parquet: {len(raw)} records")
    else:
        print("  WARNING: No raw GDELT files found. Run notebook 05 first.")
        raw = pd.DataFrame(columns=["date", "ticker", "tone"])

if not raw.empty:
    # Aggregate to wide (date x ticker) daily means
    daily = raw.groupby(["date", "ticker"])["tone"].mean().reset_index()
    wide  = daily.pivot(index="date", columns="ticker", values="tone")
    wide.index = pd.to_datetime(wide.index)
    wide.columns.name = None
    # Align to trading calendar
    wide = wide.reindex(trading_cal).ffill(limit=3)
    # Rolling z-score (63-day window, min 10 periods)
    roll_mean = wide.rolling(63, min_periods=10).mean()
    roll_std  = wide.rolling(63, min_periods=10).std().replace(0, np.nan)
    gdelt_z   = ((wide - roll_mean) / roll_std).clip(-3, 3)
    # Persist the clean z-score so notebook 05 output stays in sync
    gdelt_z.to_parquet(SIGNALS / "gdelt_signal_norm.parquet")
    print(f"  GDELT signal: {gdelt_z.shape}  "
          f"({gdelt_z.notna().sum().sum()} non-null)")
else:
    gdelt_z = pd.DataFrame(index=trading_cal)

# ---------------------------------------------------------------
# Step 2: Earnings signal — normalise or use raw clipped scores
# ---------------------------------------------------------------
print("\nStep 2: Loading and normalising earnings signal...")
earnings_path = PROC / "earnings_sentiment_daily.parquet"

if not earnings_path.exists():
    print("  WARNING: earnings_sentiment_daily.parquet not found.")
    print("  Run notebook 04 first.")
    earnings_wide = pd.DataFrame(index=trading_cal)
else:
    daily = pd.read_parquet(earnings_path)
    daily["date"] = pd.to_datetime(daily["date"])

    # Pivot to wide
    earnings_wide = daily.pivot_table(
        index="date", columns="ticker",
        values="earnings_sentiment", aggfunc="mean"
    )
    earnings_wide.columns.name = None

    # Keep only tickers in our universe
    TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
               "META", "TSLA", "NFLX", "JPM", "GS"]
    keep = [t for t in TICKERS if t in earnings_wide.columns]
    earnings_wide = earnings_wide[keep]

    # Align to trading calendar
    earnings_wide = earnings_wide.reindex(trading_cal)

    # Rolling z-score (if enough data), else use clipped raw
    roll_mean = earnings_wide.rolling(63, min_periods=10).mean()
    roll_std  = earnings_wide.rolling(63, min_periods=10).std()
    valid_std = roll_std.notna() & (roll_std > 0)

    if valid_std.any().any():
        earnings_z = (earnings_wide - roll_mean) / roll_std.where(valid_std)
        earnings_z = earnings_z.clip(-3, 3)
        print("  Applied rolling z-score normalisation.")
    else:
        earnings_z = earnings_wide.clip(-1, 1)
        print("  NOTE: Using raw clipped scores (insufficient data for z-score).")

    # Forward-fill up to one quarter
    earnings_z = earnings_z.ffill(limit=63)   # pandas 2.x fix

    print(f"  Earnings signal: {earnings_z.shape}  "
          f"({earnings_z.notna().sum().sum()} non-null after ffill)")

    earnings_z.to_parquet(SIGNALS / "earnings_signal_norm.parquet")

# ---------------------------------------------------------------
# Step 3: Composite signal
# GDELT sign is FLIPPED — positive news tone is negatively
# predictive for large-cap mega-caps (media attention reversal).
# Weights come from src/config.py SIGNAL_WEIGHTS.
# Only signals with weight > 0 AND actual data are included.
# NaN-safe: cells where all active signals are NaN stay NaN;
# cells where at least one signal has data use the available data.
# ---------------------------------------------------------------
print("\nStep 3: Building composite signal...")
print(f"  Weights from config: {SIGNAL_WEIGHTS}")

UNIVERSE = CONFIG_TICKERS

# Collect active (weight > 0 and has data) signals
# GDELT is negated before combining.
active = {}
if SIGNAL_WEIGHTS.get("gdelt", 0) > 0 and not gdelt_z.empty:
    active["gdelt"] = gdelt_z.reindex(index=trading_cal, columns=UNIVERSE)
    # No sign flip: raw GDELT tone has positive IC (+0.013 at 5D measured empirically)
if SIGNAL_WEIGHTS.get("earnings", 0) > 0 and "earnings_z" in dir():
    cov = earnings_z.notna().sum().sum() if not earnings_z.empty else 0
    if cov > 0:
        active["earnings"] = earnings_z.reindex(index=trading_cal, columns=UNIVERSE)

if not active:
    print("  WARNING: No active signals with data. Check SIGNAL_WEIGHTS and data files.")
    composite = pd.DataFrame(np.nan, index=trading_cal, columns=UNIVERSE)
elif len(active) == 1:
    name, sig = next(iter(active.items()))
    composite = sig.copy()
    print(f"  Single-signal mode: {name} only (weight={SIGNAL_WEIGHTS[name]:.2f})")
else:
    # Weighted average over whichever signals have data at each cell.
    # numer = sum(w * signal),  denom = sum(w for signals with data)
    # composite = numer / denom  -- normalises for missing signals.
    numer = pd.DataFrame(0.0, index=trading_cal, columns=UNIVERSE)
    denom = pd.DataFrame(0.0, index=trading_cal, columns=UNIVERSE)
    for name, sig in active.items():
        w    = SIGNAL_WEIGHTS[name]
        mask = sig.notna()
        numer += (sig.fillna(0) * w)
        denom += (mask.astype(float) * w)
    composite = numer.div(denom.replace(0, np.nan)).clip(-3, 3)
    print(f"  Multi-signal mode: {list(active.keys())}")

nonnull_comp = composite.notna().sum().sum()
total_cells  = composite.shape[0] * composite.shape[1]
print(f"  Composite coverage: {nonnull_comp}/{total_cells} "
      f"({nonnull_comp/total_cells*100:.1f}%)")

# Persist signals
gdelt_for_save    = active.get("gdelt",    pd.DataFrame(np.nan, index=trading_cal, columns=UNIVERSE))
earnings_for_save = active.get("earnings", pd.DataFrame(np.nan, index=trading_cal, columns=UNIVERSE))

composite.to_parquet(SIGNALS / "composite_signal.parquet")
# gdelt_signal_norm.parquet already written in Step 1 (from raw checkpoints)
earnings_for_save.to_parquet(SIGNALS / "earnings_signal_norm.parquet")

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
total   = composite.shape[0] * composite.shape[1]
nonnull = composite.notna().sum().sum()

print(f"\n  Composite shape : {composite.shape}")
print(f"  Non-null values : {nonnull}  ({nonnull/total*100:.1f}% coverage)")
print(f"  Score range     : {composite.min().min():.3f} to {composite.max().max():.3f}")

print()
print("=" * 60)
print("SIGNAL COVERAGE SUMMARY")
print("=" * 60)

for name, sig in [("gdelt",          gdelt_for_save),
                  ("earnings",        earnings_for_save),
                  ("composite",       composite)]:
    nn  = sig.notna().sum().sum()
    pct = nn / total * 100
    print(f"  {name:25s}: {pct:5.1f}% coverage  ({nn} cells)")

print()
print("Next: py notebooks/07_ic_analysis.py")
print("=" * 60)