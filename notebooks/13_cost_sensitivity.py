"""
13_cost_sensitivity.py
----------------------
Sweep transaction costs from 0 to 30 bps and measure Sharpe sensitivity.

For each cost level:
  net_ret = gross_ret - turnover * cost_bps / 10_000
  Sharpe  = ann(net_ret.mean()) / ann(net_ret.std())

Identifies the break-even cost level where Sharpe crosses zero.
This is the maximum cost the strategy can tolerate while remaining profitable.

Inputs:
  data/signals/backtest_results.parquet  (from notebook 12)

  If backtest_results.parquet is missing the positions are rebuilt from:
  data/signals/composite_signal.parquet + data/raw/prices/stock_prices.parquet

Outputs:
  data/signals/cost_sensitivity.parquet  -- Sharpe at each cost level
  Prints cost sweep table and break-even estimate.

Run:
  py notebooks/13_cost_sensitivity.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import DATA_RAW, DATA_SIGNALS, TICKERS, LONG_SHORT_QUANTILE

COST_SWEEP_BPS = [0, 2, 5, 10, 15, 20, 25, 30]
MIN_ACTIVE     = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_parquet(path):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.to_datetime(df.index)
    return df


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


def build_gross_and_turnover(signal, prices):
    daily_ret = prices.pct_change()
    ranks     = signal.rank(axis=1, pct=True)
    long      = (ranks > (1 - LONG_SHORT_QUANTILE)).astype(float)
    short     = (ranks < LONG_SHORT_QUANTILE).astype(float)
    active    = signal.notna().sum(axis=1)
    long[active  < MIN_ACTIVE] = 0.0
    short[active < MIN_ACTIVE] = 0.0
    long_n  = long.div(long.sum(axis=1).replace(0, np.nan),  axis=0).fillna(0)
    short_n = short.div(short.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    pos     = long_n - short_n
    gross   = (pos.shift(1) * daily_ret).sum(axis=1)
    tv      = pos.diff().abs().sum(axis=1)
    return gross, tv


def net_sharpe(gross, turnover, bps):
    net = gross - turnover * (bps / 10_000)
    r   = net.dropna()
    if len(r) < 5 or r.std() == 0:
        return np.nan
    return r.mean() * 252 / (r.std() * np.sqrt(252))


def net_ann_ret(gross, turnover, bps):
    net = gross - turnover * (bps / 10_000)
    return net.dropna().mean() * 252


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Cost Sensitivity Analysis")
    print("=" * 60)

    bt = load_parquet(DATA_SIGNALS / "backtest_results.parquet")

    if bt is not None and "gross_ret" in bt.columns and "turnover" in bt.columns:
        gross    = bt["gross_ret"]
        turnover = bt["turnover"]
        print("Loaded gross returns and turnover from backtest_results.parquet.")
    else:
        print("backtest_results.parquet not found -- rebuilding positions...")
        signal = load_signal("composite_signal")
        prices = load_prices()
        if signal is None or prices is None:
            print("ERROR: missing data. Run notebooks 06 and 12 first.")
            sys.exit(1)
        gross, turnover = build_gross_and_turnover(signal, prices)

    print(f"\nActive trading days: {int((gross.abs() > 0).sum())}")
    print(f"Mean daily turnover: {turnover.mean():.4f}")

    # Cost sweep
    print("\nSweeping cost levels...")
    rows = []
    for bps in COST_SWEEP_BPS:
        sh      = net_sharpe(gross, turnover, bps)
        ann_r   = net_ann_ret(gross, turnover, bps)
        ann_c   = turnover.mean() * (bps / 10_000) * 252
        rows.append({
            "cost_bps":   bps,
            "net_sharpe": sh,
            "ann_ret":    ann_r,
            "ann_cost":   ann_c,
        })

        sh_s   = f"{sh:>+8.3f}"  if np.isfinite(sh)    else "     nan"
        ann_s  = f"{ann_r:>+9.4f}" if np.isfinite(ann_r) else "      nan"
        cost_s = f"{ann_c:>8.4f}"
        print(f"  {bps:>3} bps:  Sharpe={sh_s}  Ann.ret={ann_s}  Ann.cost={cost_s}")

    df_cost = pd.DataFrame(rows)

    # Break-even estimate
    pos_bps  = df_cost.loc[df_cost["net_sharpe"] > 0, "cost_bps"]
    neg_bps  = df_cost.loc[df_cost["net_sharpe"] <= 0, "cost_bps"]
    if len(pos_bps) > 0 and len(neg_bps) > 0:
        break_even = (pos_bps.max() + neg_bps.min()) / 2.0
    elif len(pos_bps) > 0:
        break_even = float("inf")
    else:
        break_even = 0.0

    # Save
    out = DATA_SIGNALS / "cost_sensitivity.parquet"
    df_cost.to_parquet(out, index=False)
    print(f"\nCost sensitivity saved: {out.relative_to(ROOT)}")

    # Print results
    print()
    print("=" * 60)
    print("COST SENSITIVITY TABLE")
    print("=" * 60)
    print(f"{'Cost (bps)':>11}  {'Net Sharpe':>11}  {'Ann. Return':>12}  {'Ann. Cost':>10}")
    print("-" * 50)
    for _, row in df_cost.iterrows():
        sh_s = f"{row['net_sharpe']:>+11.3f}" if np.isfinite(row["net_sharpe"]) else "        nan"
        print(f"{int(row['cost_bps']):>11}  {sh_s}  "
              f"{row['ann_ret']:>+12.4f}  "
              f"{row['ann_cost']:>10.4f}")

    print()
    if np.isinf(break_even):
        print("Break-even cost: > 30 bps (strategy is profitable at all tested costs).")
    elif break_even == 0.0:
        print("Break-even cost: <= 0 bps (strategy is unprofitable even with zero costs).")
    else:
        print(f"Break-even cost: ~{break_even:.0f} bps")

    at_10 = df_cost.loc[df_cost["cost_bps"] == 10, "net_sharpe"]
    if len(at_10) > 0 and np.isfinite(at_10.values[0]):
        print(f"Sharpe at 10 bps (config default): {at_10.values[0]:+.3f}")

    print()
    print("NOTE: Results are not yet meaningful with 5-day GDELT data.")
    print("      Run full GDELT collection (notebook 05) and re-run from notebook 06.")
    print()
    print("Next: py notebooks/14_regime_portfolio.py")
    print("=" * 60)
