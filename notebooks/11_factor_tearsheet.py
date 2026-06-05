"""
11_factor_tearsheet.py
----------------------
Quantile-level factor tearsheet for the composite sentiment signal.

Methodology:
  Divide tickers into N quantiles (default 3) by daily signal rank.
  Compute mean forward return per quantile across all dates.
  A monotonically increasing Q1 -> Q3 return validates signal direction.
  The Q3-Q1 spread is the raw alpha before risk adjustment.

Additional diagnostics:
  - Hit rate: fraction of dates with IC > 0
  - Top-quantile turnover: how often the long book changes
  - Rolling 63-day IC chart (saved for dashboard use)
  - Multi-horizon IC summary

Inputs:
  data/signals/composite_signal.parquet
  data/raw/prices/fwd_returns_{h}d.parquet  for each horizon in SIGNAL_HORIZONS

Outputs:
  data/signals/tearsheet_stats.parquet   -- quantile return stats
  data/signals/rolling_ic.parquet        -- 63-day rolling IC series
  Prints factor tearsheet.

Run:
  py notebooks/11_factor_tearsheet.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import DATA_RAW, DATA_SIGNALS, TICKERS, SIGNAL_HORIZONS

PRIMARY_HORIZON = 5
N_QUANTILES     = 3
MIN_TICKERS     = 4
ROLLING_WINDOW  = 63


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


def load_fwd(horizon):
    path = DATA_RAW / "prices" / f"fwd_returns_{horizon}d.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"] if "Close" in df.columns.get_level_values(0) else df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------
def quantile_returns(signal_df, fwd_df, n_q=N_QUANTILES):
    """Returns {q_label: list_of_daily_mean_returns}."""
    common   = signal_df.index.intersection(fwd_df.index)
    q_bucket = {i + 1: [] for i in range(n_q)}

    for date in common:
        s    = signal_df.loc[date].dropna()
        r    = fwd_df.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < MIN_TICKERS:
            continue

        ranks = s[both].rank(pct=True)
        for q in range(1, n_q + 1):
            lo   = (q - 1) / n_q
            hi   = q / n_q
            mask = (ranks > lo) & (ranks <= hi) if q > 1 else ranks <= hi
            ret  = r[both][mask].mean()
            if np.isfinite(ret):
                q_bucket[q].append(ret)

    return q_bucket


def ic_series(signal_df, fwd_df):
    common = signal_df.index.intersection(fwd_df.index)
    rows   = []
    for date in common:
        s    = signal_df.loc[date].dropna()
        r    = fwd_df.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < MIN_TICKERS:
            continue
        ic, _ = spearmanr(s[both], r[both])
        if np.isfinite(ic):
            rows.append({"date": date, "ic": ic})

    if not rows:
        return pd.Series(dtype=float, name="ic")
    return pd.DataFrame(rows).set_index("date")["ic"]


def top_quantile_turnover(signal_df, n_q=N_QUANTILES):
    """Fraction of trading days on which the top-quantile composition changes."""
    prev_top  = None
    changes   = 0
    total     = 0

    for date in signal_df.index:
        row = signal_df.loc[date].dropna()
        if len(row) < MIN_TICKERS:
            continue
        k   = max(1, len(row) // n_q)
        top = frozenset(row.nlargest(k).index)

        if prev_top is not None:
            if top != prev_top:
                changes += 1
            total += 1
        prev_top = top

    return changes / total if total > 0 else np.nan


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Factor Tearsheet")
    print("=" * 60)

    signal = load_signal("composite_signal")
    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)

    fwd_primary = load_fwd(PRIMARY_HORIZON)
    if fwd_primary is None:
        print(f"ERROR: fwd_returns_{PRIMARY_HORIZON}d.parquet not found. Run notebook 01 first.")
        sys.exit(1)

    # Quantile return analysis
    print(f"\nQuantile return analysis ({N_QUANTILES} quantiles, {PRIMARY_HORIZON}D horizon)...")
    q_ret = quantile_returns(signal, fwd_primary, N_QUANTILES)

    stats_rows = []
    for q, rets in q_ret.items():
        arr = np.array(rets)
        if len(arr) == 0:
            stats_rows.append({"quantile": f"Q{q}", "mean_ret": np.nan,
                                "ann_sharpe": np.nan, "n": 0})
        else:
            mean_r = arr.mean()
            std_r  = arr.std()
            sharpe = mean_r / std_r * np.sqrt(252) if std_r > 0 else np.nan
            stats_rows.append({"quantile": f"Q{q}", "mean_ret": mean_r,
                                "ann_sharpe": sharpe, "n": len(arr)})

    stats_df = pd.DataFrame(stats_rows)

    # Save quantile stats
    out_stats = DATA_SIGNALS / "tearsheet_stats.parquet"
    stats_df.to_parquet(out_stats, index=False)
    print(f"  Tearsheet stats saved: {out_stats.relative_to(ROOT)}")

    # Rolling IC
    print(f"\nComputing {ROLLING_WINDOW}-day rolling IC...")
    ic_s = ic_series(signal, fwd_primary)
    roll_ic = ic_s.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW // 2).mean()

    if not roll_ic.empty:
        roll_ic_df = roll_ic.to_frame("rolling_ic")
        out_ric = DATA_SIGNALS / "rolling_ic.parquet"
        roll_ic_df.to_parquet(out_ric)
        print(f"  Rolling IC saved: {out_ric.relative_to(ROOT)}")

    # Hit rate
    hit_rate = float((ic_s > 0).mean()) if len(ic_s) > 0 else np.nan

    # Turnover
    print("\nComputing top-quantile turnover...")
    turnover = top_quantile_turnover(signal, N_QUANTILES)

    # Multi-horizon IC summary
    print("\nMulti-horizon IC summary...")
    horizon_rows = []
    for h in SIGNAL_HORIZONS:
        fwd_h = load_fwd(h)
        if fwd_h is None:
            continue
        ic_h = ic_series(signal, fwd_h)
        if len(ic_h) == 0:
            continue
        horizon_rows.append({
            "horizon":   h,
            "mean_ic":   ic_h.mean(),
            "hit_rate":  float((ic_h > 0).mean()),
            "n":         len(ic_h),
        })

    # Print tearsheet
    print()
    print("=" * 60)
    print("FACTOR TEARSHEET  (composite signal)")
    print("=" * 60)

    print(f"\nQuantile Returns  ({PRIMARY_HORIZON}D forward return)")
    print(f"{'Quantile':>10}  {'Mean Ret/Day':>13}  {'Ann. Sharpe':>12}  {'N obs':>6}")
    print("-" * 48)
    for _, row in stats_df.iterrows():
        mr_s = f"{row['mean_ret']:>+13.6f}" if np.isfinite(row["mean_ret"]) else "          nan"
        sh_s = f"{row['ann_sharpe']:>+12.3f}" if np.isfinite(row["ann_sharpe"]) else "         nan"
        print(f"{row['quantile']:>10}  {mr_s}  {sh_s}  {int(row['n']):>6}")

    if len(stats_df) >= 2 and stats_df["mean_ret"].notna().sum() >= 2:
        q1_ret = stats_df.loc[stats_df["quantile"] == "Q1", "mean_ret"].values
        qn_ret = stats_df.loc[stats_df["quantile"] == f"Q{N_QUANTILES}", "mean_ret"].values
        if len(q1_ret) > 0 and len(qn_ret) > 0:
            if np.isfinite(q1_ret[0]) and np.isfinite(qn_ret[0]):
                spread = qn_ret[0] - q1_ret[0]
                print(f"\n  Spread (Q{N_QUANTILES} - Q1) per day: {spread:>+.6f}"
                      f"  (ann. ~ {spread * 252:>+.3f})")

    print(f"\nHit rate (IC > 0): "
          + (f"{100*hit_rate:.1f}%" if np.isfinite(hit_rate) else "n/a"))
    print(f"Top-tercile daily turnover: "
          + (f"{100*turnover:.1f}%" if np.isfinite(turnover) else "n/a"))

    if horizon_rows:
        print(f"\nMulti-horizon IC summary:")
        print(f"{'Horizon':>8}  {'Mean IC':>8}  {'Hit Rate':>9}  {'N':>6}")
        print("-" * 37)
        for row in horizon_rows:
            print(f"{row['horizon']:>6}d    {row['mean_ic']:>+8.4f}  "
                  f"{100*row['hit_rate']:>8.1f}%  {row['n']:>6}")

    print()
    print("NOTE: Quantile spreads will be small with sparse GDELT test data.")
    print("      Run full GDELT collection for production-quality tearsheet.")
    print()
    print("Next: py notebooks/12_longshort_backtest.py")
    print("=" * 60)
