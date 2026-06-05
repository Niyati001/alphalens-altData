"""
00_diagnose_and_fix.py
----------------------
Run this FIRST to see what is in each parquet and fix the pipeline.

Diagnoses:
  1. What date ranges each signal covers
  2. Why composite has near-zero coverage
  3. Why IC tearsheet only shows GDELT
  4. Why FM says not available

Then rebuilds the composite correctly and re-runs IC + FM.

Run from project root:
  py notebooks/00_diagnose_and_fix.py
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
SIG     = ROOT / "data" / "signals"
PROC    = ROOT / "data" / "processed"
RAW     = ROOT / "data" / "raw"

sys.path.append(str(ROOT))

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
           "META", "TSLA", "NFLX", "JPM", "GS"]

# ---------------------------------------------------------------
# STEP 1: Diagnose every parquet
# ---------------------------------------------------------------
print("=" * 60)
print("DIAGNOSIS — what exists and what it contains")
print("=" * 60)

def inspect(label, path):
    if not path.exists():
        print(f"\n  {label}: MISSING — {path.name}")
        return None
    try:
        df = pd.read_parquet(path)
        if isinstance(df.index, pd.DatetimeIndex):
            nonnull = df.notna().sum().sum() if hasattr(df, "notna") else "?"
            total   = df.shape[0] * df.shape[1] if df.ndim == 2 else df.shape[0]
            pct     = f"{nonnull/total*100:.1f}%" if total > 0 else "?"
            print(f"\n  {label}:")
            print(f"    Shape  : {df.shape}")
            print(f"    Dates  : {df.index[0].date()} → {df.index[-1].date()}")
            print(f"    Non-null: {nonnull}/{total} ({pct})")
            if hasattr(df, "columns"):
                print(f"    Columns: {list(df.columns)[:8]}")
        else:
            print(f"\n  {label}: shape={df.shape}  cols={list(df.columns)[:6]}")
        return df
    except Exception as e:
        print(f"\n  {label}: ERROR reading — {e}")
        return None

gdelt_norm    = inspect("gdelt_signal_norm",         SIG / "gdelt_signal_norm.parquet")
gdelt_unflip  = inspect("gdelt_signal_raw_unflipped",SIG / "gdelt_signal_raw_unflipped.parquet")
earnings_norm = inspect("earnings_signal_norm",      SIG / "earnings_signal_norm.parquet")
composite     = inspect("composite_signal",          SIG / "composite_signal.parquet")
ic_results    = inspect("ic_results",                SIG / "ic_results.parquet")
fm_results    = inspect("fm_results",                SIG / "fm_results.parquet")
backtest      = inspect("backtest_results",          SIG / "backtest_results.parquet")

# Also check what raw GDELT files exist
gdelt_raw_files = list((RAW / "gdelt").glob("gdelt_*.parquet")) if (RAW / "gdelt").exists() else []
print(f"\n  Raw GDELT checkpoint files: {len(gdelt_raw_files)}")
if gdelt_raw_files:
    dates = sorted(f.stem.replace("gdelt_", "") for f in gdelt_raw_files
                   if f.stem.startswith("gdelt_2"))
    if dates:
        print(f"    Date range: {dates[0]} → {dates[-1]}")

# Also check earned sentiment
earned = inspect("earnings_sentiment_daily",  PROC / "earnings_sentiment_daily.parquet")
earned_scored = inspect("earnings_scored",    PROC / "earnings_scored.parquet")

# ---------------------------------------------------------------
# STEP 2: Load trading calendar
# ---------------------------------------------------------------
print()
print("=" * 60)
print("REBUILDING COMPOSITE SIGNAL")
print("=" * 60)

prices_path = RAW / "prices" / "stock_prices.parquet"
if not prices_path.exists():
    print("ERROR: stock_prices.parquet not found. Run notebook 01 first.")
    sys.exit(1)

prices = pd.read_parquet(prices_path)
if isinstance(prices.columns, pd.MultiIndex):
    if "Close" in prices.columns.get_level_values(0):
        prices = prices["Close"]
    else:
        prices = prices.iloc[:, :10]

trading_cal = prices.index
print(f"\nTrading calendar: {len(trading_cal)} days "
      f"({trading_cal[0].date()} → {trading_cal[-1].date()})")

# ---------------------------------------------------------------
# STEP 3: Rebuild GDELT signal from raw checkpoints
# ---------------------------------------------------------------
print("\nStep 1: Rebuilding GDELT signal from raw checkpoints...")

gdelt_cache = RAW / "gdelt" / "gdelt_2020_to_2024_raw.parquet"
if not gdelt_cache.exists():
    # Try combined raw
    alt = RAW / "gdelt" / "gdelt_raw.parquet"
    if alt.exists():
        gdelt_cache = alt

if gdelt_cache.exists():
    raw = pd.read_parquet(gdelt_cache)
    print(f"  Loaded {len(raw)} raw records from cache")
else:
    # Load from individual checkpoint files
    frames = []
    checkpoint_files = sorted((RAW / "gdelt").glob("gdelt_2*.parquet"))
    print(f"  Loading {len(checkpoint_files)} checkpoint files...")
    for f in checkpoint_files:
        try:
            frames.append(pd.read_parquet(f))
        except Exception:
            pass
    if not frames:
        print("  WARNING: No GDELT checkpoint files found.")
        print("  Re-run notebook 05 with COLLECT_FULL_RANGE=True")
        raw = pd.DataFrame(columns=["date", "ticker", "tone"])
    else:
        raw = pd.concat(frames, ignore_index=True)
        raw["date"] = pd.to_datetime(raw["date"])
        print(f"  Combined {len(raw)} records from checkpoints")

# Build wide GDELT signal
if not raw.empty:
    raw["date"] = pd.to_datetime(raw["date"])
    daily_gdelt = (
        raw.groupby(["date", "ticker"])["tone"]
        .mean()
        .reset_index()
    )
    gdelt_wide = daily_gdelt.pivot(
        index="date", columns="ticker", values="tone"
    )
    gdelt_wide.columns.name = None
    gdelt_wide = gdelt_wide.sort_index()
    gdelt_wide.index = pd.to_datetime(gdelt_wide.index)

    # Keep only universe tickers
    keep = [t for t in TICKERS if t in gdelt_wide.columns]
    gdelt_wide = gdelt_wide[keep]

    # Align to trading calendar
    gdelt_aligned = gdelt_wide.reindex(trading_cal).ffill(limit=3)

    # Rolling z-score
    roll_mean = gdelt_aligned.rolling(63, min_periods=10).mean()
    roll_std  = gdelt_aligned.rolling(63, min_periods=10).std().replace(0, np.nan)
    gdelt_z   = ((gdelt_aligned - roll_mean) / roll_std).clip(-3, 3)

    nonnull = gdelt_z.notna().sum().sum()
    total   = gdelt_z.shape[0] * gdelt_z.shape[1]
    print(f"  GDELT z-score: {gdelt_z.shape}  "
          f"coverage={nonnull/total*100:.1f}%")
    print(f"  Date range: {gdelt_z.first_valid_index()} → "
          f"{gdelt_z.last_valid_index()}")
else:
    print("  No GDELT data — using zeros placeholder")
    gdelt_z = pd.DataFrame(0.0, index=trading_cal, columns=TICKERS)

# ---------------------------------------------------------------
# STEP 4: Rebuild earnings signal
# ---------------------------------------------------------------
print("\nStep 2: Rebuilding earnings signal...")

earnings_daily_path = PROC / "earnings_sentiment_daily.parquet"
if not earnings_daily_path.exists():
    print("  WARNING: earnings_sentiment_daily.parquet not found.")
    print("  Run notebook 04 first.")
    earnings_z = pd.DataFrame(0.0, index=trading_cal, columns=TICKERS)
else:
    daily = pd.read_parquet(earnings_daily_path)
    daily["date"] = pd.to_datetime(daily["date"])

    # Pivot
    earnings_wide = daily.pivot_table(
        index="date", columns="ticker",
        values="earnings_sentiment", aggfunc="mean"
    )
    earnings_wide.columns.name = None

    # Add any missing tickers as NaN
    for t in TICKERS:
        if t not in earnings_wide.columns:
            earnings_wide[t] = np.nan
    earnings_wide = earnings_wide[TICKERS]

    # Align to trading calendar + forward-fill (quarterly signal)
    earnings_aligned = earnings_wide.reindex(trading_cal).ffill(limit=63)

    # Rolling z-score
    roll_mean = earnings_aligned.rolling(63, min_periods=5).mean()
    roll_std  = earnings_aligned.rolling(63, min_periods=5).std().replace(0, np.nan)
    valid     = roll_std.notna() & (roll_std > 0)

    if valid.any().any():
        earnings_z = ((earnings_aligned - roll_mean) / roll_std).clip(-3, 3)
        print("  Applied rolling z-score to earnings signal.")
    else:
        earnings_z = earnings_aligned.clip(-1, 1)
        print("  NOTE: Using raw clipped scores (not enough data for z-score).")

    nonnull = earnings_z.notna().sum().sum()
    total   = earnings_z.shape[0] * earnings_z.shape[1]
    print(f"  Earnings z: {earnings_z.shape}  "
          f"coverage={nonnull/total*100:.1f}%")

# ---------------------------------------------------------------
# STEP 5: Build composite — GDELT sign flipped
# ---------------------------------------------------------------
print("\nStep 3: Building composite (GDELT sign flipped)...")

# Ensure same shape
gdelt_z    = gdelt_z.reindex(index=trading_cal, columns=TICKERS)
earnings_z = earnings_z.reindex(index=trading_cal, columns=TICKERS)

# GDELT negated — positive news tone is lagging for mega-caps
composite = 0.5 * (-gdelt_z) + 0.5 * earnings_z

# Save all three
(-gdelt_z).to_parquet(SIG / "gdelt_signal_norm.parquet")     # flipped (used in composite)
gdelt_z.to_parquet(SIG / "gdelt_signal_raw_unflipped.parquet") # original
earnings_z.to_parquet(SIG / "earnings_signal_norm.parquet")
composite.to_parquet(SIG / "composite_signal.parquet")

nonnull = composite.notna().sum().sum()
total   = composite.shape[0] * composite.shape[1]
print(f"  Composite: {composite.shape}  "
      f"coverage={nonnull/total*100:.1f}%  "
      f"range=[{composite.min().min():.3f}, {composite.max().max():.3f}]")

# ---------------------------------------------------------------
# STEP 6: Quick IC check on new composite
# ---------------------------------------------------------------
print("\nStep 4: Quick IC check on new composite (5D)...")
from scipy.stats import spearmanr

fwd_5d_path = RAW / "prices" / "fwd_returns_5d.parquet"
if fwd_5d_path.exists():
    fwd_5d = pd.read_parquet(fwd_5d_path)
    if isinstance(fwd_5d.columns, pd.MultiIndex):
        fwd_5d = fwd_5d.iloc[:, :len(TICKERS)]
    fwd_5d.columns = TICKERS[:len(fwd_5d.columns)]

    ic_list = []
    common_dates = composite.index.intersection(fwd_5d.index)
    for date in common_dates:
        s = composite.loc[date].dropna()
        r = fwd_5d.loc[date].dropna() if date in fwd_5d.index else pd.Series()
        common = s.index.intersection(r.index)
        if len(common) < 4:
            continue
        ic, _ = spearmanr(s[common], r[common])
        ic_list.append(ic)

    if ic_list:
        arr = np.array(ic_list)
        mean_ic = arr.mean()
        icir    = mean_ic / arr.std() if arr.std() > 0 else 0
        t_stat  = mean_ic / (arr.std() / np.sqrt(len(arr))) if arr.std() > 0 else 0
        print(f"\n  Composite 5D IC  = {mean_ic:+.4f}")
        print(f"  ICIR             = {icir:+.3f}")
        print(f"  T-stat           = {t_stat:+.3f}")
        print(f"  N observations   = {len(arr)}")
        if t_stat > 2.0:
            print("  ✓ SIGNIFICANT — t > 2.0")
        elif t_stat > 1.65:
            print("  ~ MARGINAL — t > 1.65")
        else:
            print("  NOTE: t < 1.65 — run full GDELT for more observations")
    else:
        print("  No overlapping dates between signal and forward returns.")
        print("  Check that fwd_returns_5d.parquet covers same period.")
else:
    print("  fwd_returns_5d.parquet not found. Run notebook 01.")

# ---------------------------------------------------------------
# STEP 7: Instructions
# ---------------------------------------------------------------
print()
print("=" * 60)
print("NEXT STEPS")
print("=" * 60)
print()
print("Composite signal rebuilt. Now re-run the validation pipeline:")
print()
print("  py notebooks/07_ic_analysis.py")
print("  py notebooks/08_fama_macbeth.py")
print("  py notebooks/09_regime_conditional_alpha.py")
print("  py notebooks/10_signal_decay.py")
print("  py notebooks/11_factor_tearsheet.py")
print("  py notebooks/12_longshort_backtest.py")
print("  py notebooks/13_cost_sensitivity.py")
print("  py notebooks/14_regime_portfolio.py")
print("  py notebooks/15_research_report.py")
print("  streamlit run app.py")
print()
print("If IC is still near-zero, the issue is earnings signal sparsity.")
print("In that case, run: pip install sec-edgar-downloader")
print("Then: py notebooks/03_earnings_transcripts.py")
print("      py notebooks/04_finbert_scoring.py")
print("      py notebooks/00_diagnose_and_fix.py  (re-run this)")
