"""
12_longshort_backtest.py
------------------------
Long-short equity backtest driven by the composite sentiment signal.

Construction:
  Each day, go long the top-33% signal tickers (equal weight within leg)
  and short the bottom-33% (equal weight within leg). Net exposure = 0.
  Positions use a 1-day execution lag (signal at T -> positions from T+1).

Transaction costs:
  10 bps per unit of turnover (TRANSACTION_COST_BPS from config).

Benchmark:
  Equal-weighted average of the 10-stock universe (proxy for SPY).

Inputs:
  data/signals/composite_signal.parquet
  data/raw/prices/stock_prices.parquet

Outputs:
  data/signals/backtest_results.parquet   -- daily PnL, gross/net/bench
  Prints performance summary table.

Run:
  py notebooks/12_longshort_backtest.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import (DATA_RAW, DATA_SIGNALS, TICKERS,
                        TRANSACTION_COST_BPS, LONG_SHORT_QUANTILE)

MIN_ACTIVE = 4  # minimum non-null signal tickers to take a position


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_signal(name):
    path = DATA_SIGNALS / f"{name}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(0)
    return df[[t for t in TICKERS if t in df.columns]]


def load_prices():
    df = pd.read_parquet(DATA_RAW / "prices" / "stock_prices.parquet")
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"] if "Close" in df.columns.get_level_values(0) else df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------
def build_positions(signal_df, quantile=LONG_SHORT_QUANTILE):
    """
    Returns DataFrame of portfolio weights (long positive, short negative).
    Row sums to zero (dollar-neutral long-short).
    """
    ranks = signal_df.rank(axis=1, pct=True)
    long  = (ranks > (1 - quantile)).astype(float)
    short = (ranks < quantile).astype(float)

    # Zero out rows with too few active signals
    active = signal_df.notna().sum(axis=1)
    long[active < MIN_ACTIVE]  = 0.0
    short[active < MIN_ACTIVE] = 0.0

    long_norm  = long.div(long.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    short_norm = short.div(short.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    return long_norm - short_norm


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------
def perf_stats(ret_series, label="Strategy"):
    r = ret_series.dropna()
    n = len(r)
    if n < 5:
        return {"label": label, "ann_ret": np.nan, "ann_vol": np.nan,
                "sharpe": np.nan, "max_dd": np.nan, "n_days": n}

    ann_ret = r.mean() * 252
    ann_vol = r.std()  * np.sqrt(252)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else np.nan

    cum     = (1 + r).cumprod()
    roll_mx = cum.cummax()
    max_dd  = ((cum - roll_mx) / roll_mx).min()

    return {"label": label, "ann_ret": ann_ret, "ann_vol": ann_vol,
            "sharpe": sharpe, "max_dd": max_dd, "n_days": n}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Long-Short Backtest")
    print("=" * 60)

    signal = load_signal("composite_signal")
    prices = load_prices()

    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)

    daily_ret = prices.pct_change()

    print(f"\nBuilding positions (long-short quantile = {LONG_SHORT_QUANTILE:.0%})...")
    positions = build_positions(signal, LONG_SHORT_QUANTILE)

    # 1-day execution lag
    pos_lagged = positions.shift(1)

    # Daily PnL
    gross_ret = (pos_lagged * daily_ret).sum(axis=1)

    # Turnover and cost
    turnover   = positions.diff().abs().sum(axis=1)
    cost_daily = turnover * (TRANSACTION_COST_BPS / 10_000)
    net_ret    = gross_ret - cost_daily

    # Benchmark (equal-weight universe)
    bench_ret = daily_ret.mean(axis=1)

    # Trim to signal's active date range
    first_active = (positions.abs().sum(axis=1) > 0).idxmax()
    gross_ret  = gross_ret[first_active:]
    net_ret    = net_ret[first_active:]
    cost_daily = cost_daily[first_active:]
    turnover   = turnover[first_active:]
    bench_ret  = bench_ret[first_active:]

    print(f"  Active date range: {first_active.date()} to {gross_ret.index[-1].date()}")
    print(f"  Trading days with active positions: "
          f"{int((positions[first_active:].abs().sum(axis=1) > 0).sum())}")

    # Save results
    pnl_df = pd.DataFrame({
        "gross_ret": gross_ret,
        "net_ret":   net_ret,
        "cost":      cost_daily,
        "turnover":  turnover,
        "bench_ret": bench_ret,
    })
    out = DATA_SIGNALS / "backtest_results.parquet"
    pnl_df.to_parquet(out)
    print(f"\nBacktest PnL saved: {out.relative_to(ROOT)}")

    # Performance stats
    gross_s = perf_stats(gross_ret, "Gross L/S")
    net_s   = perf_stats(net_ret,   f"Net L/S ({TRANSACTION_COST_BPS} bps)")
    bench_s = perf_stats(bench_ret, "Equal-wt bench")

    ann_cost     = cost_daily.mean() * 252
    daily_turn   = turnover.mean()
    active_days  = int((positions[first_active:].abs().sum(axis=1) > 0).sum())

    # Print table
    print()
    print("=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    header = f"{'Metric':22s}  {'Gross L/S':>12}  {f'Net ({TRANSACTION_COST_BPS}bps)':>12}  {'Bench':>12}"
    print(header)
    print("-" * len(header))

    def f(x):
        return f"{x:>+12.4f}" if np.isfinite(x) else "         nan"

    for key, label in [("ann_ret", "Ann. Return"),
                       ("ann_vol", "Ann. Volatility"),
                       ("sharpe",  "Sharpe Ratio"),
                       ("max_dd",  "Max Drawdown")]:
        print(f"{label:22s}  {f(gross_s[key])}  {f(net_s[key])}  {f(bench_s[key])}")

    print(f"\n  Config cost: {TRANSACTION_COST_BPS} bps per unit turnover")
    print(f"  Mean daily turnover: {daily_turn:.4f}  (ann. {daily_turn * 252:.2f}x)")
    print(f"  Ann. cost drag: {ann_cost:>+.4f}")
    print(f"  Active trading days: {active_days}")

    print()
    print("NOTE: Signal is sparse (5-day GDELT test window).")
    print("      Gross/net returns are meaningless until full GDELT data is collected.")
    print("      Run COLLECT_FULL_RANGE=True in notebook 05 and re-run notebooks 06-12.")
    print()
    print("Next: py notebooks/13_cost_sensitivity.py")
    print("=" * 60)
